"""评测执行：跑 predict 函数 → 写 predictions.jsonl → 算 summary.json。

产物目录约定（artifacts/<run_name>/）：
    predictions.jsonl   逐句：case_id / domain / gold / pred / ok / reason / latency_ms
    summary.json        汇总：overall / by_domain（strict 与 normalized 两套）；latency 分桶；memory
    run_meta.json       后端身份、用例来源、运行参数、设备与环境、耗时

性能口径：
- latency_ms 是每句从"喂输入"到"拿到 top-1"的墙钟时间，含 Python 侧组句/束搜开销，
  不含模型加载（load_ms 单列）。调用方负责预热。
- 延迟按句长分桶（≤8 / 9–14 / ≥15 字）报 p50/p95/p99，均值单列。
- RSS 用 psutil 取本进程，运行前后各采一次，峰值取 peak_wset（Windows）。
"""

from __future__ import annotations

import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

from .datasets import EvalCase
from .metrics import SentenceResult, score

_LEN_BUCKETS = (("<=8", 0, 8), ("9-14", 9, 14), (">=15", 15, 10**9))


def _env_snapshot() -> dict:
    import psutil

    vm = psutil.virtual_memory()
    info: dict = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(vm.total / 2**30, 1),
    }
    try:
        import onnxruntime as ort

        info["onnxruntime"] = ort.__version__
        info["ort_providers"] = ort.get_available_providers()
    except Exception:  # noqa: BLE001
        info["onnxruntime"] = None
    try:
        import torch

        info["torch"] = torch.__version__
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_mem_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except Exception:  # noqa: BLE001
        info["torch"] = None
    return info


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def _latency_block(results: list[SentenceResult]) -> dict:
    lat = [r.latency_ms for r in results if r.latency_ms is not None]
    by_len: dict[str, dict] = {}
    for label, lo, hi in _LEN_BUCKETS:
        sub = [
            r.latency_ms for r in results if r.latency_ms is not None and lo <= len(r.gold) <= hi
        ]
        by_len[label] = {
            "n": len(sub),
            "mean_ms": round(sum(sub) / len(sub), 2) if sub else None,
            "p50_ms": round(_percentile(sub, 50), 2) if sub else None,
            "p95_ms": round(_percentile(sub, 95), 2) if sub else None,
            "p99_ms": round(_percentile(sub, 99), 2) if sub else None,
        }
    total_s = sum(lat) / 1000
    return {
        "n": len(lat),
        "mean_ms": round(sum(lat) / len(lat), 2) if lat else None,
        "p50_ms": round(_percentile(lat, 50), 2) if lat else None,
        "p95_ms": round(_percentile(lat, 95), 2) if lat else None,
        "p99_ms": round(_percentile(lat, 99), 2) if lat else None,
        "min_ms": round(min(lat), 2) if lat else None,
        "max_ms": round(max(lat), 2) if lat else None,
        "throughput_sps": round(len(lat) / total_s, 3) if total_s > 0 else None,
        "by_len": by_len,
    }


def _count_reasons(results: list[SentenceResult]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in results:
        if r.reason:
            out[r.reason] = out.get(r.reason, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _asdict(r: SentenceResult) -> dict:
    return {
        "case_id": r.case_id,
        "domain": r.domain,
        "gold": r.gold,
        "pred": r.pred,
        "ok": r.ok,
        "reason": r.reason,
        "latency_ms": r.latency_ms,
    }


def run_cases(
    predict,
    cases: list[EvalCase],
    *,
    out_dir: Path,
    backend_info: dict,
    case_meta: dict,
    run_params: dict,
    load_ms: float = 0.0,
) -> dict:
    """predict(case) -> SentenceResult。逐句写盘，最后写 summary / meta。"""
    import psutil

    proc = psutil.Process()
    out_dir.mkdir(parents=True, exist_ok=True)
    rss_before_mb = proc.memory_info().rss / 2**20
    t0 = time.perf_counter()
    results: list[SentenceResult] = []
    pred_path = out_dir / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for i, case in enumerate(cases, start=1):
            r = predict(case)
            results.append(r)
            f.write(json.dumps(_asdict(r), ensure_ascii=False) + "\n")
            if i % 200 == 0 or i == len(cases):
                print(f"  [{i}/{len(cases)}] {time.perf_counter() - t0:.0f}s", flush=True)
    elapsed = time.perf_counter() - t0
    rss_after_mb = proc.memory_info().rss / 2**20
    peak_mb = getattr(proc.memory_info(), "peak_wset", None)
    peak_mb = peak_mb / 2**20 if peak_mb else None

    summary = {
        "normalized": score(results, strict=False),
        "strict": score(results, strict=True),
        "failures": {
            "count": sum(1 for r in results if not r.ok),
            "reasons": _count_reasons(results),
        },
        "latency": _latency_block(results),
        "memory": {
            "rss_before_mb": round(rss_before_mb, 1),
            "rss_after_mb": round(rss_after_mb, 1),
            "peak_wset_mb": round(peak_mb, 1) if peak_mb else None,
            "load_ms": round(load_ms, 1),
        },
        "wall_clock_s": round(elapsed, 2),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    meta = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "backend": backend_info,
        "cases": case_meta,
        "params": run_params,
        "environment": _env_snapshot(),
        "n_cases": len(cases),
        "elapsed_s": round(elapsed, 2),
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def load_predictions(path: Path) -> list[SentenceResult]:
    out: list[SentenceResult] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(SentenceResult(**json.loads(line)))
    return out
