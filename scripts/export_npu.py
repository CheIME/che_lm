import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
import torch

from che_lm.config import CheLMConfig
from che_lm.model import CheLM
from che_lm.vocab import Vocab


def load_backbone(
    ckpt_path: Path,
    vocab_path: Path,
    untrained: bool,
) -> tuple[torch.nn.Module, CheLMConfig]:
    if untrained:
        vocab_size = len(Vocab.load(vocab_path)) if vocab_path.exists() else 9000
        cfg = CheLMConfig(vocab_size=vocab_size)
        model = CheLM(cfg).eval()
        print(f"[提示] 使用随机权重导出主干 (H={cfg.hidden_size}, L={cfg.num_layers})")
        return model.backbone, cfg

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"未找到 {ckpt_path}，可先加 --untrained 提前测 NPU 延迟与算子落核。"
        )

    ckpt: dict[str, Any] = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg_dict: dict[str, Any] = ckpt["config"]
    cfg = CheLMConfig(**cfg_dict)
    model = CheLM(cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    print(f"已加载 {ckpt_path} (Epoch {ckpt.get('epoch', '?')})")
    return model.backbone, cfg


def export_static_onnx(
    backbone: torch.nn.Module,
    dummy_embeds: torch.Tensor,
    dummy_mask: torch.Tensor,
    onnx_path: Path,
) -> None:
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            backbone,
            (dummy_embeds, dummy_mask),
            str(onnx_path),
            input_names=["inputs_embeds", "attn_mask"],
            output_names=["py_hidden"],
            opset_version=17,
            do_constant_folding=True,
            dynamo=False,
        )
    mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"已导出静态 ONNX: {onnx_path} ({mb:.2f} MB)")


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = a.reshape(-1).astype(np.float64)
    b_flat = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(a_flat) * np.linalg.norm(b_flat))
    return float(np.dot(a_flat, b_flat) / denom) if denom > 0 else 0.0


def benchmark_device(
    core: ov.Core,
    ov_model: ov.Model,
    device: str,
    embeds_np: np.ndarray,
    mask_np: np.ndarray,
    ref_out: np.ndarray,
    warmup: int,
    runs: int,
) -> None:
    print(f"\n=== 设备: {device} ({core.get_property(device, 'FULL_DEVICE_NAME')}) ===")

    t_compile0 = time.perf_counter()
    # LATENCY 模式告诉 OpenVINO 压单次响应时间，而不是攒大 Batch 刷吞吐
    compiled = core.compile_model(
        ov_model,
        device,
        config={"PERFORMANCE_HINT": "LATENCY"},
    )
    compile_ms = (time.perf_counter() - t_compile0) * 1000.0
    print(f"  编译/加载缓存耗时 : {compile_ms:.1f} ms")

    infer_req = compiled.create_infer_request()
    inputs = {"inputs_embeds": embeds_np, "attn_mask": mask_np}

    # 预热 + 数值对拍
    for _ in range(warmup):
        infer_req.infer(inputs)

    out_np = np.array(infer_req.get_output_tensor(0).data, copy=True)
    max_diff = float(np.max(np.abs(out_np - ref_out)))
    mean_diff = float(np.mean(np.abs(out_np - ref_out)))
    cos_sim = cosine_similarity(out_np, ref_out)
    print(
        f"  数值对拍 vs PyTorch: max_diff={max_diff:.5f} | mean_diff={mean_diff:.6f} | cos_sim={cos_sim:.6f}"
    )

    # 正式计时（复用同一 InferRequest，测稳态延迟分布）
    latencies_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        infer_req.infer(inputs)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    print(
        f"  延迟 ({runs} 次)    : "
        f"P50={np.percentile(arr, 50):.2f} ms | "
        f"P95={np.percentile(arr, 95):.2f} ms | "
        f"P99={np.percentile(arr, 99):.2f} ms | "
        f"Mean={np.mean(arr):.2f} ms"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="导出 che-lm 静态主干并在 CPU/NPU 压测"
    )
    parser.add_argument("--ckpt", default="checkpoints/best.pt")
    parser.add_argument("--vocab", default="data/vocab.json")
    parser.add_argument(
        "--batch-size", type=int, default=1, help="1=双拼/单路径，4=全拼多路径并行"
    )
    parser.add_argument("--out-dir", default="exports")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--runs", type=int, default=200)
    parser.add_argument(
        "--untrained", action="store_true", help="用随机权重提前做导出与 NPU 测速"
    )
    args = parser.parse_args()

    torch.manual_seed(42)
    backbone, cfg = load_backbone(Path(args.ckpt), Path(args.vocab), args.untrained)

    # 构造固定静态形状输入（模拟 12 字上文 + 6 音节输入，其余位置为 PAD 掩码）
    bsz = args.batch_size
    dummy_embeds = torch.randn(bsz, cfg.seq_len, cfg.hidden_size, dtype=torch.float32)
    dummy_mask = torch.full(
        (bsz, 1, 1, cfg.seq_len), cfg.mask_value, dtype=torch.float32
    )
    dummy_mask[:, :, :, 35:54] = 0.0

    with torch.no_grad():
        ref_out = backbone(dummy_embeds, dummy_mask).numpy()

    out_dir = Path(args.out_dir)
    onnx_path = out_dir / f"backbone_b{bsz}.onnx"
    export_static_onnx(backbone, dummy_embeds, dummy_mask, onnx_path)

    # 初始化 OpenVINO 并开启磁盘编译缓存（让 NPU 跳过重复图编译）
    cache_dir = out_dir / "ov_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    core = ov.Core()
    core.set_property({"CACHE_DIR": str(cache_dir)})
    ov_model = core.read_model(str(onnx_path))

    embeds_np = dummy_embeds.numpy()
    mask_np = dummy_mask.numpy()

    available = core.available_devices
    print(f"OpenVINO 可用设备: {available}")

    targets = [dev for dev in ("CPU", "NPU") if dev in available]
    if "NPU" not in available:
        print("[提示] 未检测到 NPU 设备，请确认 Intel NPU 驱动已安装。")

    for dev in targets:
        benchmark_device(
            core, ov_model, dev, embeds_np, mask_np, ref_out, args.warmup, args.runs
        )


if __name__ == "__main__":
    main()
