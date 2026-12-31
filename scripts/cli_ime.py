import argparse
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from che_lm.config import CheLMConfig
from che_lm.frontend import FixedAnchorPacker
from che_lm.loss import CheLMLoss
from che_lm.model import CheLM
from che_lm.segmenter import PinyinSegmenter
from che_lm.vocab import Vocab

CTX_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z]+|[0-9]+|.")


@dataclass
class Candidate:
    text: str
    syllables: list[str]
    score: float
    slot_top3: list[list[tuple[str, float]]]


def tokenize_context(text: str) -> list[str]:
    """与 encode_dataset.py 对齐：英文段转 [ENG]，数字段转 [NUM]，跳过空白"""
    tokens: list[str] = []
    for match in CTX_TOKEN_RE.finditer(text):
        seg = match.group(0)
        ch0 = seg[0]
        if "\u4e00" <= ch0 <= "\u9fff":
            tokens.append(ch0)
        elif ch0.isascii() and ch0.isalpha():
            tokens.append("[ENG]")
        elif ch0.isdigit():
            tokens.append("[NUM]")
        elif seg.isspace():
            continue
        else:
            tokens.append(ch0)
    return tokens


def beam_decode_path(
    log_probs: torch.Tensor,
    syllables: list[str],
    seg_score: float,
    vocab: Vocab,
    beam_size: int = 8,
    per_slot_k: int = 6,
) -> list[Candidate]:
    """
    在单条音节路径的发射对数概率 [m, V] 上做轻量 Beam Search，产出 Top-K 整句候选。
    （Stage 4 接入 N-gram 转移表时，只需在循环里叠加转移分即可）
    """
    m = len(syllables)
    slot_top3: list[list[tuple[str, float]]] = []
    beams: list[tuple[float, list[int]]] = [(0.0, [])]

    for t in range(m):
        k = min(per_slot_k, log_probs.size(-1))
        top_vals, top_ids = torch.topk(log_probs[t], k=k)
        vals_list = top_vals.tolist()
        ids_list = top_ids.tolist()

        slot_top3.append(
            [
                (vocab.decode(cid), float(torch.exp(torch.tensor(lp)).item()))
                for cid, lp in zip(ids_list[:3], vals_list[:3])
            ]
        )

        next_beams: list[tuple[float, list[int]]] = []
        for prev_score, prev_ids in beams:
            for cid, lp in zip(ids_list, vals_list):
                if lp <= -999.0:  # 跳过被同音掩码屏蔽的位置
                    continue
                next_beams.append((prev_score + lp, [*prev_ids, cid]))

        next_beams.sort(key=lambda item: item[0], reverse=True)
        beams = next_beams[:beam_size]

    candidates: list[Candidate] = []
    for sum_lp, cids in beams:
        # 长度归一化 + 轻微切分先验，让 xi'an (2字) 能和 xian (1字) 公平竞争
        norm_score = (sum_lp / max(1, m)) + 0.15 * (seg_score / max(1, m))
        text = "".join(vocab.decode(cid) for cid in cids)
        candidates.append(
            Candidate(
                text=text,
                syllables=syllables,
                score=norm_score,
                slot_top3=slot_top3,
            )
        )
    return candidates


@torch.no_grad()
def predict(
    context_text: str,
    raw_pinyin: str,
    model: CheLM,
    criterion: CheLMLoss,
    packer: FixedAnchorPacker,
    segmenter: PinyinSegmenter,
    vocab: Vocab,
    cfg: CheLMConfig,
    device: torch.device,
    top_k: int = 5,
    seg_top_k: int = 1,
) -> tuple[list[Candidate], float]:
    paths = segmenter.segment(raw_pinyin, top_k=seg_top_k)
    if not paths:
        return [], 0.0

    ctx_tokens = tokenize_context(context_text)
    batch_inputs = [(ctx_tokens, path) for path, _ in paths]
    input_ids, attn_mask = packer.pack_batch(batch_inputs)

    input_ids = input_ids.to(device)
    attn_mask = attn_mask.to(device)
    py_ids = input_ids[:, cfg.sep_pos + 1 :]

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    logits = model(input_ids, attn_mask).float()
    masked_logits = criterion.apply_homophone_mask(logits, py_ids)
    log_probs = F.log_softmax(masked_logits, dim=-1).cpu()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    all_cands: list[Candidate] = []
    for idx, (syls, seg_score) in enumerate(paths):
        all_cands.extend(
            beam_decode_path(log_probs[idx, : len(syls)], syls, seg_score, vocab)
        )

    all_cands.sort(key=lambda c: c.score, reverse=True)
    deduped: list[Candidate] = []
    seen_texts: set[str] = set()
    for cand in all_cands:
        if cand.text not in seen_texts:
            seen_texts.add(cand.text)
            deduped.append(cand)
            if len(deduped) >= top_k:
                break

    return deduped, elapsed_ms


def load_model(
    ckpt_path: Path,
    vocab: Vocab,
    device: torch.device,
    untrained: bool,
) -> tuple[CheLM, CheLMConfig]:
    if untrained:
        cfg = CheLMConfig(vocab_size=len(vocab))
        model = CheLM(cfg).to(device).eval()
        print("[提示] 当前为未训练随机权重模式，仅用于测试切分与交互界面。")
        return model, cfg

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"未找到权重文件 {ckpt_path}。可先训练生成，或加 --untrained 试跑交互界面。"
        )

    ckpt: dict[str, Any] = torch.load(ckpt_path, map_location=device, weights_only=True)
    cfg_dict: dict[str, Any] = ckpt["config"]
    cfg = CheLMConfig(**cfg_dict)
    model = CheLM(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    metrics: dict[str, float] = ckpt.get("val_metrics", {})
    epoch = ckpt.get("epoch", "?")
    char_acc = metrics.get("char_acc", 0.0) * 100
    sent_acc = metrics.get("sent_acc", 0.0) * 100
    print(
        f"已加载 {ckpt_path} (Epoch {epoch} | CharAcc={char_acc:.2f}% | SentAcc@1={sent_acc:.2f}%)"
    )
    return model, cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="che-lm 交互式命令行试打工具")
    parser.add_argument("--ckpt", default="checkpoints/best.pt")
    parser.add_argument("--vocab", default="data/vocab.json")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--seg-top-k", type=int, default=1, help="音节切分路径数（默认 1）"
    )
    parser.add_argument(
        "--untrained", action="store_true", help="用随机权重先体验交互与切分"
    )
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    vocab = Vocab.load(args.vocab)
    model, cfg = load_model(Path(args.ckpt), vocab, device, args.untrained)
    criterion = CheLMLoss(vocab).to(device)
    packer = FixedAnchorPacker(cfg, vocab.token_to_id)
    segmenter = PinyinSegmenter(vocab, max_len=cfg.max_py_len)

    print(f"推理设备: {device} | 词表: {len(vocab)}")
    print("指令: 输入拼音直接预测 | 输入 1-5 选字上屏 | 直接输中文追加上文")
    print(
        "      /ctx <文本> 设置上文 | /clear 清空上文 | /debug 开关槽位概率 | /q 退出"
    )
    print("-" * 72)

    context = ""
    last_cands: list[Candidate] = []
    debug_mode = False

    while True:
        ctx_preview = context[-20:] if context else "(空)"
        try:
            line = input(f"[上文: {ctx_preview}] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if not line:
            continue
        if line in ("/q", "/quit", "/exit"):
            break
        if line == "/clear":
            context = ""
            last_cands = []
            print("  已清空上文。")
            continue
        if line == "/debug":
            debug_mode = not debug_mode
            print(f"  槽位调试模式: {'开' if debug_mode else '关'}")
            continue
        if line.startswith("/ctx "):
            context = line[5:].strip()
            last_cands = []
            continue

        # 选字上屏（1..5）
        if line.isdigit() and last_cands:
            idx = int(line) - 1
            if 0 <= idx < len(last_cands):
                chosen = last_cands[idx].text
                context += chosen
                last_cands = []
                print(f"  上屏: {chosen}  (当前句: {context[-cfg.max_ctx_len:]})")
            else:
                print(f"  编号超出范围 (1..{len(last_cands)})。")
            continue

        # 直接输入中文/标点 -> 追加到上文，方便快速测试各种上下文消歧
        if any("\u4e00" <= ch <= "\u9fff" for ch in line):
            context += line
            last_cands = []
            continue

        # 拼音推理
        cands, ms = predict(
            context,
            line,
            model,
            criterion,
            packer,
            segmenter,
            vocab,
            cfg,
            device,
            seg_top_k=args.seg_top_k,
        )
        if not cands:
            print("  无法切分为合法拼音音节，请检查拼写（或用空格隔开音节）。")
            continue

        last_cands = cands
        print(f"  耗时: {ms:.2f} ms ({device.type})")
        for i, cand in enumerate(cands, start=1):
            syl_str = "'".join(cand.syllables)
            print(f"  {i}. {cand.text:<18} [{syl_str}]  (score={cand.score:.3f})")

        if debug_mode:
            best = cands[0]
            print("  [Top-1 逐槽位分布]")
            for syl, top3 in zip(best.syllables, best.slot_top3):
                dist = " ".join(f"{ch}:{p * 100:4.1f}%" for ch, p in top3)
                print(f"    {syl:<6} -> {dist}")


if __name__ == "__main__":
    main()
