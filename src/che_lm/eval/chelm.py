"""che_lm v1 推理器（评测用）：支持 cuda / cpu（PyTorch bf16 autocast）与 npu / igpu（OpenVINO bf16）。

流程与 scripts/cli_ime.py 的 predict() 完全一致：
    音节切分 Top-K 路径（默认 Top-1） → pack → embedder → **backbone（设备）** → lm_head → 同音 mask → 逐路径 beam → 合并去重
只有 backbone 切到目标设备；embedder / lm_head / 同音 mask 留在 PyTorch fp32（查表 + 一次 matmul，非瓶颈，
且避免同音边界在低精度下抖动）。所有设备 backbone 精度统一 bf16。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from che_lm.config import CheLMConfig
from che_lm.frontend import FixedAnchorPacker, InputEmbedder
from che_lm.loss import CheLMLoss
from che_lm.model import CheLM, EncoderBackbone
from che_lm.segmenter import PinyinSegmenter
from che_lm.vocab import Vocab, is_hanzi

CTX_TOKEN_RE = __import__("re").compile(
    r"[\u4e00-\u9fff\u3400-\u4dbf\U00020000-\U0002ffff]|[A-Za-z]+|[0-9]+|."
)


def tokenize_context(text: str) -> list[str]:
    """与 encode_dataset.py / cli_ime.py 对齐。"""
    tokens: list[str] = []
    for match in CTX_TOKEN_RE.finditer(text):
        seg = match.group(0)
        ch0 = seg[0]
        if is_hanzi(ch0):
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


class BackboneExecutor:
    """统一的 backbone 调用接口：embeds [B,96,H] + mask [B,1,1,96] → hidden [B,32,H]（torch, fp32 回传）。"""

    name = "base"

    def __call__(self, embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def info(self) -> dict:
        return {"executor": self.name}


class TorchBackbone(BackboneExecutor):
    """PyTorch 原生：cuda / cpu，bf16 autocast。

    CPU 上 bf16 autocast 需要 AVX512-BF16 等原生指令；只有 AVX2 的机器 PyTorch 会打警告并
    **禁用 autocast**，实际跑 fp32 还多一层 fallback 开销。这里检测 CPU 能力，不支持就诚实跑
    fp32 并在 info 里记录。线程数固定，避免 16 线程跑 4 层小模型时线程开销大于计算。
    """

    def __init__(
        self,
        backbone: EncoderBackbone,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        threads: int | None = None,
    ):
        self.backbone = backbone.to(device).eval()
        self.device = device
        self.cpu_capability: str | None = None
        if device.type == "cpu":
            cap = torch.backends.cpu.get_cpu_capability()
            self.dtype = dtype if "BF16" in cap else torch.float32
            self.cpu_capability = cap
            if threads:
                torch.set_num_threads(threads)
        else:
            self.dtype = dtype
        self.name = f"torch-{device.type}"

    @torch.inference_mode()
    def __call__(self, embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        embeds = embeds.to(self.device, non_blocking=True)
        mask = mask.to(self.device, non_blocking=True)
        if self.dtype == torch.float32:
            h = self.backbone(embeds, mask)
        else:
            with torch.autocast(device_type=self.device.type, dtype=self.dtype):
                h = self.backbone(embeds, mask)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return h.float().cpu()

    def info(self) -> dict:
        d: dict = {"executor": self.name, "dtype": str(self.dtype).replace("torch.", "")}
        if self.cpu_capability:
            d["cpu_capability"] = self.cpu_capability
            d["threads"] = torch.get_num_threads()
        return d


class OpenVINOBackbone(BackboneExecutor):
    """OpenVINO：NPU / Intel iGPU。embeds 在 PyTorch 侧算好再喂。

    精度：目标 bf16。Intel NPU 插件只接受 f16 / i8（INFERENCE_PRECISION_HINT 校验），所以 NPU 实际跑 f16，
    info 里如实记录 requested_precision / precision_hint，报告时与 bf16 臂分列。iGPU（Arc）支持 bf16。
    """

    def __init__(
        self,
        backbone: EncoderBackbone,
        cfg: CheLMConfig,
        device: str,
        cache_dir: Path,
        onnx_dir: Path,
        batch_sizes: tuple[int, ...] = (1, 2, 3),
    ):
        import openvino as ov

        self.device = device
        self.name = f"openvino-{device}"
        self.onnx_dir = onnx_dir
        self.batch_sizes = batch_sizes
        onnx_dir.mkdir(parents=True, exist_ok=True)
        self._export_all(backbone, cfg, batch_sizes, onnx_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        core = ov.Core()
        core.set_property({"CACHE_DIR": str(cache_dir)})
        self.core = core
        self._compiled: dict[str, Any] = {}
        self._reqs: dict[str, Any] = {}
        self.device_name = core.get_property(device, "FULL_DEVICE_NAME")
        self.requested_precision = "bf16"
        self.precision_hint = "f16" if device == "NPU" else "bf16"

    def _onnx_path(self, bsz: int) -> Path:
        return self.onnx_dir / f"backbone_b{bsz}.onnx"

    @staticmethod
    def _export_all(
        backbone: EncoderBackbone, cfg: CheLMConfig, batch_sizes: tuple[int, ...], onnx_dir: Path
    ) -> None:
        """每个 batch size 导一张静态图（OpenVINO NPU 对静态形状最友好）。"""
        for bsz in batch_sizes:
            e = torch.randn(bsz, cfg.seq_len, cfg.hidden_size)
            m = torch.full((bsz, 1, 1, cfg.seq_len), cfg.mask_value)
            with torch.no_grad():
                torch.onnx.export(
                    backbone.to("cpu").eval(),
                    (e, m),
                    str(onnx_dir / f"backbone_b{bsz}.onnx"),
                    input_names=["inputs_embeds", "attn_mask"],
                    output_names=["py_hidden"],
                    opset_version=17,
                    do_constant_folding=True,
                    dynamo=False,
                )

    def _session(self, bsz: int):

        key = f"b{bsz}"
        if key not in self._compiled:
            m = self.core.read_model(str(self._onnx_path(bsz)))
            compiled = self.core.compile_model(
                m,
                self.device,
                config={
                    "PERFORMANCE_HINT": "LATENCY",
                    "INFERENCE_PRECISION_HINT": self.precision_hint,
                },
            )
            self._compiled[key] = compiled
            self._reqs[key] = compiled.create_infer_request()
        return self._reqs[key]

    @torch.inference_mode()
    def __call__(self, embeds: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz = embeds.shape[0]
        req = self._session(bsz)
        req.infer({"inputs_embeds": embeds.numpy(), "attn_mask": mask.numpy()})
        return torch.from_numpy(np.array(req.get_output_tensor(0).data, copy=True))

    def info(self) -> dict:
        return {
            "executor": self.name,
            "device_name": self.device_name,
            "requested_precision": self.requested_precision,
            "precision_hint": self.precision_hint,
            "note": None
            if self.precision_hint == self.requested_precision
            else "NPU plugin supports f16/i8 only",
        }


class CheLMRunner:
    """端到端：case → top-1 句子。predict() 的逻辑搬自 cli_ime.py，backbone 可替换。"""

    def __init__(
        self,
        ckpt: Path,
        vocab_path: Path,
        executor: BackboneExecutor,
        *,
        beam_size: int = 8,
        per_slot_k: int = 6,
        seg_top_k: int = 1,
    ):
        ckpt_d: dict[str, Any] = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.cfg = CheLMConfig(**ckpt_d["config"])
        self.vocab = Vocab.load(vocab_path)
        model = CheLM(self.cfg)
        model.load_state_dict(ckpt_d["model_state_dict"])
        model.eval()
        self.epoch = ckpt_d.get("epoch")
        self.val_metrics = ckpt_d.get("val_metrics", {})
        self.embedder: InputEmbedder = model.embedder.cpu()
        self.lm_head = model.lm_head.cpu()
        self.criterion = CheLMLoss(self.vocab).cpu()
        self.packer = FixedAnchorPacker(self.cfg, self.vocab.token_to_id)
        self.segmenter = PinyinSegmenter(self.vocab, max_len=self.cfg.max_py_len)
        self.executor = executor
        self.beam_size = beam_size
        self.per_slot_k = per_slot_k
        self.seg_top_k = seg_top_k

    @torch.inference_mode()
    def _beam_path(self, log_probs: torch.Tensor, seg_score: float) -> list[tuple[str, float]]:
        m = log_probs.shape[0]
        beams: list[tuple[float, list[int]]] = [(0.0, [])]
        for t in range(m):
            k = min(self.per_slot_k, log_probs.size(-1))
            vals, ids = torch.topk(log_probs[t], k=k)
            vals_l, ids_l = vals.tolist(), ids.tolist()
            nxt: list[tuple[float, list[int]]] = []
            for score, prev in beams:
                for cid, lp in zip(ids_l, vals_l, strict=True):
                    if lp <= -999.0:
                        continue
                    nxt.append((score + lp, [*prev, cid]))
            nxt.sort(key=lambda x: x[0], reverse=True)
            beams = nxt[: self.beam_size]
        out = []
        for sum_lp, cids in beams:
            norm = (sum_lp / max(1, m)) + 0.15 * (seg_score / max(1, m))
            out.append(("".join(self.vocab.decode(c) for c in cids), norm))
        return out

    @torch.inference_mode()
    def predict(self, context: str, raw_pinyin: str, top_k: int = 5) -> list[tuple[str, float]]:
        paths = self.segmenter.segment(raw_pinyin, top_k=self.seg_top_k)
        if not paths:
            return []
        ctx_tokens = tokenize_context(context)
        batch = [(ctx_tokens, path) for path, _ in paths]
        input_ids, attn_mask = self.packer.pack_batch(batch)
        py_ids = input_ids[:, self.cfg.sep_pos + 1 :]
        embeds = self.embedder(input_ids)
        py_hidden = self.executor(embeds, attn_mask)  # [B,32,H] fp32 cpu
        logits = self.lm_head(py_hidden).float()
        masked = self.criterion.apply_homophone_mask(logits, py_ids)
        log_probs = F.log_softmax(masked, dim=-1)
        cands = []
        for idx, (syls, seg_score) in enumerate(paths):
            cands.extend(self._beam_path(log_probs[idx, : len(syls)], seg_score))
        cands.sort(key=lambda c: c[1], reverse=True)
        seen: set[str] = set()
        out = []
        for text, score in cands:
            if text not in seen:
                seen.add(text)
                out.append((text, score))
                if len(out) >= top_k:
                    break
        return out


def build_runner(
    ckpt: Path,
    vocab: Path,
    device: str,
    *,
    export_dir: Path,
    beam: int = 8,
    seg_top_k: int = 1,
) -> tuple[CheLMRunner, dict]:
    """device: cuda | cpu | npu | igpu。返回 (runner, info)。"""
    ckpt_d: dict[str, Any] = torch.load(ckpt, map_location="cpu", weights_only=True)
    cfg = CheLMConfig(**ckpt_d["config"])
    model = CheLM(cfg)
    model.load_state_dict(ckpt_d["model_state_dict"])
    model.eval()
    backbone = model.backbone

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available")
        ex: BackboneExecutor = TorchBackbone(backbone, torch.device("cuda"), torch.bfloat16)
    elif device == "cpu":
        # 4 线程：与知意 example.py 的 intra_op=4 对齐；16 线程跑 4 层小模型线程开销大于计算
        ex = TorchBackbone(backbone, torch.device("cpu"), torch.bfloat16, threads=4)
    elif device in ("npu", "igpu"):
        ov_dev = "NPU" if device == "npu" else "GPU.0"
        batch_sizes = tuple(range(1, max(1, seg_top_k) + 1))
        ex = OpenVINOBackbone(
            backbone, cfg, ov_dev, export_dir / "ov_cache", export_dir, batch_sizes=batch_sizes
        )
    else:
        raise ValueError(f"unknown device {device!r}")

    runner = CheLMRunner(ckpt, vocab, ex, beam_size=beam, seg_top_k=seg_top_k)
    info = {
        "executor": ex.info(),
        "epoch": runner.epoch,
        "val_metrics_at_train": runner.val_metrics,
        "params_m": round(sum(p.numel() for p in model.parameters()) / 1e6, 2),
        "cfg": {
            k: getattr(cfg, k)
            for k in ("hidden_size", "num_layers", "num_heads", "ffn_size", "vocab_size", "seq_len")
        },
    }
    return runner, info
