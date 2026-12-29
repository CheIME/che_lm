import argparse
import dataclasses
import hashlib
import math
import os
import random
import time
import warnings
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from che_lm.config import CheLMConfig
from che_lm.dataset import IGNORE_ID, PinyinDataset
from che_lm.frontend import FixedAnchorPacker
from che_lm.logger import TrainLogger, configure_console
from che_lm.loss import CheLMLoss
from che_lm.model import CheLM
from che_lm.vocab import Vocab

# 固定探针句：覆盖同音消歧、无上文长句、纯简拼、末位半码，每轮肉眼看进步
PROBE_CASES: list[tuple[str, list[str], str]] = [
    ("二十一", ["shi", "ji"], "同音消歧(世纪)"),
    ("理论联系", ["shi", "ji"], "同音消歧(实际)"),
    ("现在几点了，我看一下", ["shi", "jian"], "同音消歧(时间)"),
    ("这是一起重要的历史", ["shi", "jian"], "同音消歧(事件)"),
    (
        "",
        [
            "jin",
            "tian",
            "tian",
            "qi",
            "zhen",
            "bu",
            "cuo",
            "wo",
            "men",
            "qu",
            "san",
            "bu",
        ],
        "零上文长句",
    ),
    ("今天晚上", ["w", "m", "q", "ch", "h", "g"], "纯简拼(我们去吃火锅)"),
    ("打开电脑准备", ["xie", "dai", "m"], "末位半码(写代码)"),
]

EVAL_COUNTERS: tuple[str, ...] = (
    "char_correct",
    "char_total",
    "sent_correct",
    "sent_total",
    "char_correct_zero",
    "char_total_zero",
    "sent_correct_zero",
    "sent_total_zero",
    "char_correct_ctx",
    "char_total_ctx",
    "sent_correct_ctx",
    "sent_total_ctx",
)

# 验证集按拼音长度分桶（含），桶上界取 cfg.max_py_len 以内的部分
LEN_BUCKETS: tuple[tuple[int, int], ...] = ((1, 4), (5, 8), (9, 16), (17, 32))


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(_worker_id: int) -> None:
    """
    PyTorch 的 worker 循环已按 base_seed + worker_id 设过 torch/random 种子；
    这里再显式同步一次 Python random，确保 spawn 模式下各 worker 的切窗/增强互不重复。
    """
    random.seed(torch.initial_seed())


def get_lr_scale(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.01) -> float:
    """线性 Warmup + 余弦退火倍率"""
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return min_ratio + (1.0 - min_ratio) * cosine


def build_optimizer(
    model: CheLM, lr: float, weight_decay: float, fused: bool = False
) -> torch.optim.AdamW:
    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    no_decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.98),
        eps=1e-8,
        fused=fused,
    )


@torch.inference_mode()
def evaluate(
    model: CheLM,
    criterion: CheLMLoss,
    loader: DataLoader,
    cfg: CheLMConfig,
    device: torch.device,
    use_bf16: bool,
    source_names: list[str],
) -> dict[str, Any]:
    model.eval()
    py_start = cfg.sep_pos + 1
    n_src = max(1, len(source_names))

    # 累加器全部留在 GPU 上，只在函数结束时同步一次，避免每个 batch 都强制同步
    loss_sum = torch.zeros((), device=device, dtype=torch.float32)
    homo_sum = torch.zeros((), device=device, dtype=torch.float32)
    full_sum = torch.zeros((), device=device, dtype=torch.float32)
    acc = {name: torch.zeros((), device=device, dtype=torch.long) for name in EVAL_COUNTERS}
    n_buckets = len(LEN_BUCKETS)
    len_acc = {
        name: torch.zeros(n_buckets, device=device, dtype=torch.long)
        for name in ("char_correct", "char_total", "sent_ok", "sent_total")
    }
    src_acc = {
        name: torch.zeros(n_src, device=device, dtype=torch.long)
        for name in ("char_correct", "char_total", "sent_ok", "sent_total")
    }

    for input_ids, attn_mask, labels, src in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        src = src.to(device, non_blocking=True)
        py_ids = input_ids[:, py_start:]

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(input_ids, attn_mask)
            loss, loss_homo, loss_full = criterion(logits, py_ids, labels)

        valid = labels != IGNORE_ID
        n_valid = valid.sum()
        loss_sum += loss.float() * n_valid
        homo_sum += loss_homo.float() * n_valid
        full_sum += loss_full.float() * n_valid

        # 同音字约束下取 Argmax，算 Char Acc 与 Sent Acc@1
        masked_logits = criterion.apply_homophone_mask(logits.float(), py_ids)
        preds = masked_logits.argmax(dim=-1)  # [B, 16]
        correct = (preds == labels) & valid
        sent_ok = ((preds == labels) | ~valid).all(dim=1)

        acc["char_correct"] += correct.sum()
        acc["char_total"] += n_valid
        acc["sent_correct"] += sent_ok.sum()
        acc["sent_total"] += labels.size(0)

        # 最后一个上文槽位为 PAD 即零上文样本；用于区分“吃进上文”与“纯靠拼音猜”
        has_ctx = input_ids[:, cfg.sep_pos - 1] != cfg.pad_id
        zero_ctx = ~has_ctx
        acc["char_correct_zero"] += (correct & zero_ctx.unsqueeze(1)).sum()
        acc["char_total_zero"] += (valid & zero_ctx.unsqueeze(1)).sum()
        acc["sent_correct_zero"] += (sent_ok & zero_ctx).sum()
        acc["sent_total_zero"] += zero_ctx.sum()
        acc["char_correct_ctx"] += (correct & has_ctx.unsqueeze(1)).sum()
        acc["char_total_ctx"] += (valid & has_ctx.unsqueeze(1)).sum()
        acc["sent_correct_ctx"] += (sent_ok & has_ctx).sum()
        acc["sent_total_ctx"] += has_ctx.sum()

        # 按拼音长度分桶（整句能力要看 17 字以上的桶）
        m = valid.sum(dim=1)  # [B]
        char_ok = correct.sum(dim=1)
        char_n = valid.sum(dim=1)
        for bi, (lo, hi) in enumerate(LEN_BUCKETS):
            if lo > cfg.max_py_len:
                break
            in_b = (m >= lo) & (m <= hi)
            len_acc["char_correct"][bi] += (char_ok * in_b).sum()
            len_acc["char_total"][bi] += (char_n * in_b).sum()
            len_acc["sent_ok"][bi] += (sent_ok & in_b).sum()
            len_acc["sent_total"][bi] += in_b.sum()

        # 按来源
        src_acc["char_correct"].index_add_(0, src, char_ok)
        src_acc["char_total"].index_add_(0, src, char_n)
        src_acc["sent_ok"].index_add_(0, src, sent_ok.long())
        src_acc["sent_total"].index_add_(0, src, torch.ones_like(src))

    loss_values = torch.stack((loss_sum, homo_sum, full_sum)).cpu().tolist()
    acc_values = dict(
        zip(
            EVAL_COUNTERS,
            torch.stack([acc[name] for name in EVAL_COUNTERS]).cpu().tolist(),
            strict=True,
        )
    )
    total_tokens = max(1, int(acc_values["char_total"]))

    def safe_ratio(numerator: float, denominator: float) -> float:
        return float(numerator) / float(denominator) if denominator > 0 else 0.0

    metrics: dict[str, Any] = {
        "loss": loss_values[0] / total_tokens,
        "homo_loss": loss_values[1] / total_tokens,
        "full_loss": loss_values[2] / total_tokens,
        "char_acc": safe_ratio(acc_values["char_correct"], acc_values["char_total"]),
        "sent_acc": safe_ratio(acc_values["sent_correct"], acc_values["sent_total"]),
        "char_acc_zero_ctx": safe_ratio(
            acc_values["char_correct_zero"], acc_values["char_total_zero"]
        ),
        "sent_acc_zero_ctx": safe_ratio(
            acc_values["sent_correct_zero"], acc_values["sent_total_zero"]
        ),
        "char_acc_with_ctx": safe_ratio(
            acc_values["char_correct_ctx"], acc_values["char_total_ctx"]
        ),
        "sent_acc_with_ctx": safe_ratio(
            acc_values["sent_correct_ctx"], acc_values["sent_total_ctx"]
        ),
    }
    len_values = {k: v.cpu().tolist() for k, v in len_acc.items()}
    for bi, (lo, hi) in enumerate(LEN_BUCKETS):
        if lo > cfg.max_py_len:
            break
        key = f"len_{lo}_{min(hi, cfg.max_py_len)}"
        metrics[f"sent_acc_{key}"] = safe_ratio(
            len_values["sent_ok"][bi], len_values["sent_total"][bi]
        )
        metrics[f"char_acc_{key}"] = safe_ratio(
            len_values["char_correct"][bi], len_values["char_total"][bi]
        )
        metrics[f"samples_{key}"] = float(len_values["sent_total"][bi])
    src_values = {k: v.cpu().tolist() for k, v in src_acc.items()}
    metrics["per_source"] = [
        {
            "name": source_names[i] if i < len(source_names) else f"src{i}",
            "samples": src_values["sent_total"][i],
            "char_acc": safe_ratio(src_values["char_correct"][i], src_values["char_total"][i]),
            "sent_acc": safe_ratio(src_values["sent_ok"][i], src_values["sent_total"][i]),
        }
        for i in range(n_src)
        if src_values["sent_total"][i] > 0
    ]
    return metrics


def format_extra_lines(val_metrics: dict[str, Any], cfg: CheLMConfig) -> list[str]:
    """分长度 / 分来源两行，给肉眼检查用；数值同时进了 metrics.jsonl。"""
    parts = []
    for lo, hi in LEN_BUCKETS:
        if lo > cfg.max_py_len:
            break
        hi = min(hi, cfg.max_py_len)
        key = f"len_{lo}_{hi}"
        if val_metrics[f"samples_{key}"] > 0:
            parts.append(
                f"{lo}-{hi}字: SentAcc={val_metrics[f'sent_acc_{key}'] * 100:.2f}% "
                f"(n={int(val_metrics[f'samples_{key}']):,})"
            )
    lines = ["  分长度 | " + " | ".join(parts)] if parts else []
    per_src = val_metrics.get("per_source") or []
    if len(per_src) > 1:
        lines.append(
            "  分来源 | "
            + ", ".join(
                f"{s['name']} {s['sent_acc'] * 100:.1f}%(n={int(s['samples']):,})" for s in per_src
            )
        )
    return lines


@torch.inference_mode()
def run_probes(
    model: CheLM,
    criterion: CheLMLoss,
    packer: FixedAnchorPacker,
    vocab: Vocab,
    cfg: CheLMConfig,
    device: torch.device,
) -> list[str]:
    model.eval()
    input_ids, attn_mask = packer.pack_batch([(ctx, py) for ctx, py, _ in PROBE_CASES])
    input_ids = input_ids.to(device)
    attn_mask = attn_mask.to(device)
    py_ids = input_ids[:, cfg.sep_pos + 1 :]

    logits = model(input_ids, attn_mask)
    preds = criterion.apply_homophone_mask(logits.float(), py_ids).argmax(dim=-1).cpu()

    lines = ["  [探针验收]"]
    for i, (ctx, py, note) in enumerate(PROBE_CASES):
        text = "".join(vocab.decode(int(tid)) for tid in preds[i, : len(py)])
        ctx_show = ctx if ctx else "(无上文)"
        lines.append(f"    {note:<16} | {ctx_show} + {' '.join(py)} -> {text}")
    return lines


def atomic_torch_save(obj: dict[str, Any], path: Path) -> None:
    """先写临时文件再原子替换，避免断电/中断把已有 checkpoint 写坏。"""
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def resolve_resume_path(resume: str, out_dir: Path) -> Path:
    if resume in ("auto", "last"):
        path = out_dir / "last.pt"
    else:
        path = Path(resume)
        if path.is_dir():
            path = path / "last.pt"
    if not path.exists():
        raise FileNotFoundError(f"恢复训练失败：找不到检查点 {path}")
    return path


def capture_rng_state(loader_generator: torch.Generator) -> dict[str, Any]:
    state: dict[str, Any] = {
        "torch": torch.get_rng_state(),
        "python": random.getstate(),
        "loader_generator": loader_generator.get_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(
    state: dict[str, Any] | None,
    loader_generator: torch.Generator,
    tracker: TrainLogger,
) -> None:
    if not state:
        return
    if "torch" in state:
        torch.set_rng_state(state["torch"])
    if "python" in state:
        random.setstate(state["python"])
    if "loader_generator" in state:
        loader_generator.set_state(state["loader_generator"])
    if torch.cuda.is_available() and "cuda" in state:
        cuda_states = state["cuda"]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)
        elif cuda_states:
            tracker.warning(
                "检查点保存的 CUDA RNG 状态数量 (%d) 与当前设备数 (%d) 不一致，仅恢复第 0 张卡",
                len(cuda_states),
                torch.cuda.device_count(),
            )
            torch.cuda.set_rng_state(cuda_states[0])


def main() -> None:
    configure_console()
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-pt", default="data/train.pt")
    parser.add_argument("--val-pt", default="data/val.pt")
    parser.add_argument("--vocab", default="data/vocab.json")
    parser.add_argument("--out-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--aux-weight", type=float, default=0.15)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-interval", type=int, default=200)
    parser.add_argument("--num-layers", type=int, default=None, help="覆盖 config 的层数")
    parser.add_argument("--hidden-size", type=int, default=None, help="覆盖 config 的隐藏维度")
    parser.add_argument("--num-heads", type=int, default=None, help="覆盖 config 的注意力头数")
    parser.add_argument("--ffn-size", type=int, default=None, help="覆盖 config 的 FFN 维度")
    parser.add_argument(
        "--long-end-prob",
        type=float,
        default=0.15,
        help="训练集选 13 字以上整句完整词尾的概率（0 关闭；验证集不受影响）",
    )
    parser.add_argument(
        "--no-fused-adam",
        action="store_true",
        help="关闭 fused AdamW（CUDA 上默认开启，减少每步 kernel 数）",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="auto=有 CUDA 就用；cpu=强制不开独显（本地冒烟用）",
    )
    parser.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="从检查点恢复训练；不填路径时读取 <out-dir>/last.pt",
    )
    parser.add_argument(
        "--tb-dir",
        default=None,
        help="TensorBoard 日志目录，默认 <out-dir>/tensorboard",
    )
    parser.add_argument(
        "--keep-epochs",
        type=int,
        default=0,
        help="只保留最近 N 个 epoch_*.pt（0 表示全部保留）",
    )
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs 必须 >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size 必须 >= 1")
    if args.log_interval < 1:
        parser.error("--log-interval 必须 >= 1")
    if args.num_workers < 0:
        parser.error("--num-workers 必须 >= 0")
    if args.keep_epochs < 0:
        parser.error("--keep-epochs 必须 >= 0")
    if not 0.0 <= args.long_end_prob <= 1.0:
        parser.error("--long-end-prob 必须在 [0, 1] 之间")

    set_seed(args.seed)
    want_cuda = torch.cuda.is_available() and args.device != "cpu"
    device = torch.device("cuda" if want_cuda or args.device == "cuda" else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    vocab_path = Path(args.vocab)
    vocab = Vocab.load(vocab_path)
    overrides = {
        k: v
        for k, v in (
            ("num_layers", args.num_layers),
            ("hidden_size", args.hidden_size),
            ("num_heads", args.num_heads),
            ("ffn_size", args.ffn_size),
        )
        if v is not None
    }
    cfg = CheLMConfig(vocab_size=len(vocab), **overrides)
    packer = FixedAnchorPacker(cfg, vocab.token_to_id)
    vocab_sha256 = hashlib.sha256(vocab_path.read_bytes()).hexdigest()

    train_ds = PinyinDataset(
        args.train_pt, cfg, vocab, is_train=True, long_end_prob=args.long_end_prob
    )
    val_ds = PinyinDataset(args.val_pt, cfg, vocab, is_train=False)

    out_dir = Path(args.out_dir)
    tb_dir = Path(args.tb_dir) if args.tb_dir else None
    with TrainLogger(out_dir=out_dir, tb_dir=tb_dir) as tracker:
        pin_memory = device.type == "cuda"
        persistent_workers = args.num_workers > 0
        loader_generator = torch.Generator()
        loader_generator.manual_seed(args.seed)
        val_generator = torch.Generator()
        val_generator.manual_seed(args.seed)

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            worker_init_fn=seed_worker,
            generator=loader_generator,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            worker_init_fn=seed_worker,
            generator=val_generator,
        )
        if len(train_loader) == 0:
            raise ValueError(
                f"训练集样本数 ({len(train_ds)}) 小于 batch_size ({args.batch_size})，"
                "drop_last=True 下没有可训练 batch"
            )
        if len(val_loader) == 0:
            raise ValueError("验证集为空，无法评估")

        model = CheLM(cfg).to(device)
        criterion = CheLMLoss(vocab, aux_weight=args.aux_weight).to(device)
        optimizer = build_optimizer(
            model,
            lr=args.lr,
            weight_decay=args.weight_decay,
            fused=device.type == "cuda" and not args.no_fused_adam,
        )

        epoch_steps = len(train_loader)
        total_steps = args.epochs * epoch_steps
        warmup_steps = int(total_steps * 0.05)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda step: get_lr_scale(step, total_steps, warmup_steps),
        )

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        start_epoch = 1
        global_step = 0
        best_sent_acc = -1.0
        best_epoch: int | None = None
        resume_path: Path | None = None

        if args.resume:
            resume_path = resolve_resume_path(args.resume, out_dir)
            ckpt = torch.load(resume_path, map_location="cpu", weights_only=True)

            saved_cfg = ckpt.get("config")
            if isinstance(saved_cfg, dict):
                current_cfg = dataclasses.asdict(cfg)
                mismatches = {
                    key: (saved_cfg.get(key), current_cfg.get(key))
                    for key in sorted(set(saved_cfg) | set(current_cfg))
                    if saved_cfg.get(key) != current_cfg.get(key)
                }
                if mismatches:
                    raise ValueError(f"检查点模型配置与当前配置不一致: {mismatches}")

            saved_vocab_sha = ckpt.get("vocab_sha256")
            if saved_vocab_sha is not None and saved_vocab_sha != vocab_sha256:
                raise ValueError(
                    f"检查点词表哈希不一致: ckpt={saved_vocab_sha} current={vocab_sha256}"
                )

            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            global_step = int(ckpt.get("global_step", 0))
            if "scheduler_state_dict" in ckpt:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            else:
                tracker.warning(
                    "检查点缺少 scheduler_state_dict，学习率调度器将按 global_step 快进"
                )
                with warnings.catch_warnings():
                    # 这里只是恢复旧格式检查点的调度器进度，并非训练步前误调 step
                    warnings.simplefilter("ignore", category=UserWarning)
                    for _ in range(global_step):
                        scheduler.step()

            start_epoch = int(ckpt.get("epoch", 0)) + 1
            saved_val = ckpt.get("val_metrics", {})
            if "best_sent_acc" in ckpt:
                best_sent_acc = float(ckpt["best_sent_acc"])
            else:
                best_sent_acc = float(saved_val.get("sent_acc", -1.0))
            saved_best_epoch = ckpt.get("best_epoch")
            if saved_best_epoch is not None:
                best_epoch = int(saved_best_epoch)
            elif "best_sent_acc" not in ckpt and "sent_acc" in saved_val:
                best_epoch = int(ckpt.get("epoch", 0))

            restore_rng_state(ckpt.get("rng_state"), loader_generator, tracker)
            tracker.log_resume_info(
                resume_path,
                last_epoch=start_epoch - 1,
                global_step=global_step,
                best_sent_acc=best_sent_acc,
                saved_args=ckpt.get("args"),
                current_args=vars(args),
            )

        tracker.write_run_config(
            {
                "device": str(device),
                "use_bf16": use_bf16,
                "total_params": total_params,
                "trainable_params": trainable_params,
                "vocab_size": len(vocab),
                "vocab_sha256": vocab_sha256,
                "train_samples": len(train_ds),
                "val_samples": len(val_ds),
                "epoch_steps": epoch_steps,
                "total_steps": total_steps,
                "warmup_steps": warmup_steps,
                "resumed_from": str(resume_path) if resume_path else None,
                "args": vars(args),
                "model_config": dataclasses.asdict(cfg),
                "source_names": val_ds.source_names,
                "long_end_prob": args.long_end_prob,
            }
        )
        tracker.log_startup(
            device=device,
            use_bf16=use_bf16,
            total_params=total_params,
            trainable_params=trainable_params,
            vocab_size=len(vocab),
            train_samples=len(train_ds),
            val_samples=len(val_ds),
            batch_size=args.batch_size,
            total_steps=total_steps,
            warmup_steps=warmup_steps,
        )

        if start_epoch > args.epochs:
            tracker.log_already_done(start_epoch - 1, args.epochs)
            return

        py_start = cfg.sep_pos + 1

        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            t0 = time.perf_counter()
            t_window = t0

            # 训练窗口/整轮累加器全部留在 GPU，只在打日志时同步
            win_loss = torch.zeros((), device=device, dtype=torch.float32)
            win_homo = torch.zeros((), device=device, dtype=torch.float32)
            win_full = torch.zeros((), device=device, dtype=torch.float32)
            win_grad = torch.zeros((), device=device, dtype=torch.float32)
            win_tokens = torch.zeros((), device=device, dtype=torch.long)
            win_steps = 0
            win_samples = 0

            ep_loss_sum = 0.0
            ep_homo_sum = 0.0
            ep_full_sum = 0.0
            ep_grad_sum = 0.0
            ep_tokens = 0
            ep_steps = 0

            for step_in_epoch, (input_ids, attn_mask, labels, _src) in enumerate(
                train_loader, start=1
            ):
                input_ids = input_ids.to(device, non_blocking=True)
                attn_mask = attn_mask.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                py_ids = input_ids[:, py_start:]
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16
                ):
                    # 只对有效拼音槽位过 lm_head（数学上与全量 logits 等价，见 CheLMLoss.forward_hidden）
                    py_hidden = model.forward_hidden(input_ids, attn_mask)
                    loss, loss_homo, loss_full = criterion.forward_hidden(
                        py_hidden, py_ids, labels, model.lm_head
                    )

                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                global_step += 1

                valid_count = (labels != IGNORE_ID).sum()
                win_loss += loss.detach().float() * valid_count
                win_homo += loss_homo.float() * valid_count
                win_full += loss_full.float() * valid_count
                win_grad += grad_norm.detach().float()
                win_tokens += valid_count
                win_steps += 1
                win_samples += labels.size(0)

                if step_in_epoch % args.log_interval == 0 or step_in_epoch == epoch_steps:
                    win_loss_v, win_homo_v, win_full_v, win_grad_v = (
                        torch.stack((win_loss, win_homo, win_full, win_grad)).cpu().tolist()
                    )
                    win_tokens_count = int(win_tokens.item())
                    token_den = max(1, win_tokens_count)
                    cur_lr = float(scheduler.get_last_lr()[0])
                    now = time.perf_counter()
                    window_sec = max(1e-9, now - t_window)

                    tracker.log_train_step(
                        epoch=epoch,
                        step_in_epoch=step_in_epoch,
                        epoch_steps=epoch_steps,
                        global_step=global_step,
                        window_steps=win_steps,
                        tokens=win_tokens_count,
                        loss=win_loss_v / token_den,
                        homo_loss=win_homo_v / token_den,
                        full_loss=win_full_v / token_den,
                        grad_norm=win_grad_v / max(1, win_steps),
                        lr=cur_lr,
                        samples_per_sec=win_samples / window_sec,
                        window_sec=window_sec,
                    )

                    ep_loss_sum += win_loss_v
                    ep_homo_sum += win_homo_v
                    ep_full_sum += win_full_v
                    ep_grad_sum += win_grad_v
                    ep_tokens += win_tokens_count
                    ep_steps += win_steps

                    win_loss.zero_()
                    win_homo.zero_()
                    win_full.zero_()
                    win_grad.zero_()
                    win_tokens.zero_()
                    win_steps = 0
                    win_samples = 0
                    t_window = time.perf_counter()

            train_sec = time.perf_counter() - t0
            train_metrics = {
                "loss": ep_loss_sum / max(1, ep_tokens),
                "homo_loss": ep_homo_sum / max(1, ep_tokens),
                "full_loss": ep_full_sum / max(1, ep_tokens),
                "grad_norm": ep_grad_sum / max(1, ep_steps),
            }

            val_t0 = time.perf_counter()
            val_metrics = evaluate(
                model, criterion, val_loader, cfg, device, use_bf16, val_ds.source_names
            )
            val_sec = time.perf_counter() - val_t0
            probe_lines = run_probes(model, criterion, packer, vocab, cfg, device)
            extra_lines = format_extra_lines(val_metrics, cfg)

            is_best = val_metrics["sent_acc"] > best_sent_acc
            if is_best:
                best_sent_acc = val_metrics["sent_acc"]
                best_epoch = epoch

            ckpt = {
                "epoch": epoch,
                "global_step": global_step,
                "config": dataclasses.asdict(cfg),
                "args": vars(args),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_metrics": val_metrics,
                "best_sent_acc": best_sent_acc,
                "best_epoch": best_epoch,
                "vocab_sha256": vocab_sha256,
                "rng_state": capture_rng_state(loader_generator),
            }
            epoch_path = out_dir / f"epoch_{epoch:03d}.pt"
            last_path = out_dir / "last.pt"
            best_path = out_dir / "best.pt"
            atomic_torch_save(ckpt, epoch_path)
            atomic_torch_save(ckpt, last_path)
            if is_best:
                atomic_torch_save(ckpt, best_path)

            if args.keep_epochs > 0:
                epoch_files = sorted(out_dir.glob("epoch_*.pt"))
                for stale in epoch_files[: -args.keep_epochs]:
                    stale.unlink(missing_ok=True)

            tracker.log_epoch(
                epoch=epoch,
                total_epochs=args.epochs,
                global_step=global_step,
                train_metrics=train_metrics,
                val_metrics=val_metrics,
                train_sec=train_sec,
                val_sec=val_sec,
                probe_lines=probe_lines,
                is_best=is_best,
                best_sent_acc=best_sent_acc,
                best_epoch=best_epoch,
                lr=float(scheduler.get_last_lr()[0]),
                epoch_path=epoch_path,
                last_path=last_path,
                best_path=best_path if is_best else None,
                extra_lines=extra_lines,
            )


if __name__ == "__main__":
    main()
