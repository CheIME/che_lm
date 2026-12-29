import argparse
import time
from pathlib import Path

import numpy as np
import openvino as ov
import torch

from che_lm.config import CheLMConfig
from che_lm.model import CheLM

# (档位名, num_layers, hidden_size, num_heads, ffn_size)
PRESETS: list[tuple[str, int, int, int, int]] = [
    ("V1  4L×256", 4, 256, 4, 1024),
    ("V2  6L×384", 6, 384, 6, 1536),
    ("V2+ 6L×512", 6, 512, 8, 2048),
    ("V3  8L×512", 8, 512, 8, 2048),
]


def bench_one(
    core: ov.Core,
    onnx_path: Path,
    device: str,
    embeds_np: np.ndarray,
    mask_np: np.ndarray,
    warmup: int,
    runs: int,
) -> tuple[float, float, float]:
    """返回 (编译/加载耗时ms, P50 ms, P95 ms)"""
    ov_model = core.read_model(str(onnx_path))

    t0 = time.perf_counter()
    compiled = core.compile_model(
        ov_model,
        device,
        config={"PERFORMANCE_HINT": "LATENCY"},
    )
    compile_ms = (time.perf_counter() - t0) * 1000.0

    req = compiled.create_infer_request()
    inputs = {"inputs_embeds": embeds_np, "attn_mask": mask_np}

    for _ in range(warmup):
        req.infer(inputs)

    latencies: list[float] = []
    for _ in range(runs):
        ts = time.perf_counter()
        req.infer(inputs)
        latencies.append((time.perf_counter() - ts) * 1000.0)

    arr = np.asarray(latencies, dtype=np.float64)
    return compile_ms, float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="横评不同规模主干在 NPU/CPU 上的静态图延迟"
    )
    parser.add_argument("--out-dir", default="exports/scale_bench")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--runs", type=int, default=500)
    parser.add_argument("--with-cpu", action="store_true", help="同时测 CPU 兜底延迟")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "ov_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    core = ov.Core()
    core.set_property({"CACHE_DIR": str(cache_dir)})

    devices = ["NPU"] if "NPU" in core.available_devices else []
    if args.with_cpu and "CPU" in core.available_devices:
        devices.append("CPU")
    assert devices, f"未检测到可用目标设备，当前可用: {core.available_devices}"

    print(f"测速设备: {devices} | 每组迭代: {args.runs} 次 (FP16 on NPU, FP32 on CPU)")
    print("-" * 92)
    header = (
        f"{'规格':<12} | {'主干参数':>8} | {'设备':<4} | "
        f"{'B=1 P50':>8} | {'B=1 P95':>8} | {'B=4 P50':>8} | {'B=4 P95':>8} | {'B=4 编译':>9}"
    )
    print(header)
    print("-" * 92)

    torch.manual_seed(42)

    for name, layers, hidden, heads, ffn in PRESETS:
        cfg = CheLMConfig(
            vocab_size=8500,
            num_layers=layers,
            hidden_size=hidden,
            num_heads=heads,
            ffn_size=ffn,
        )
        model = CheLM(cfg).eval()
        backbone = model.backbone
        backbone_params_m = sum(p.numel() for p in backbone.parameters()) / 1e6

        onnx_paths: dict[int, Path] = {}
        inputs_np: dict[int, tuple[np.ndarray, np.ndarray]] = {}

        for bsz in (1, 4):
            dummy_embeds = torch.randn(
                bsz, cfg.seq_len, cfg.hidden_size, dtype=torch.float32
            )
            dummy_mask = torch.full(
                (bsz, 1, 1, cfg.seq_len), cfg.mask_value, dtype=torch.float32
            )
            dummy_mask[:, :, :, 35:54] = 0.0

            tag = name.split()[0].lower().replace("+", "p")
            onnx_path = out_dir / f"{tag}_{layers}l{hidden}_b{bsz}.onnx"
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
            onnx_paths[bsz] = onnx_path
            inputs_np[bsz] = (dummy_embeds.numpy(), dummy_mask.numpy())

        for dev in devices:
            _, b1_p50, b1_p95 = bench_one(
                core,
                onnx_paths[1],
                dev,
                inputs_np[1][0],
                inputs_np[1][1],
                args.warmup,
                args.runs,
            )
            b4_comp, b4_p50, b4_p95 = bench_one(
                core,
                onnx_paths[4],
                dev,
                inputs_np[4][0],
                inputs_np[4][1],
                args.warmup,
                args.runs,
            )
            print(
                f"{name:<12} | {backbone_params_m:6.2f} M | {dev:<4} | "
                f"{b1_p50:6.2f}ms | {b1_p95:6.2f}ms | {b4_p50:6.2f}ms | {b4_p95:6.2f}ms | {b4_comp:7.0f}ms",
                flush=True,
            )

    print("-" * 92)


if __name__ == "__main__":
    main()
