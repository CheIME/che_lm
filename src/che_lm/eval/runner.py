"""评测执行：跑后端 → 写 predictions.jsonl → 算 summary.json。

产物目录约定（artifacts/<run_name>/）：
    predictions.jsonl   逐句：case_id / domain / gold / pred / ok / reason / latency_ms
    summary.json        汇总：overall / by_domain，strict 与 normalized 两套
    run_meta.json       后端身份、用例来源、运行参数、耗时
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from .backends.base import Backend
from .datasets import EvalCase
from .metrics import SentenceResult, score


def run_cases(
    backend: Backend,
    cases: list[EvalCase],
    *,
    out_dir: Path,
    case_meta: dict,
    run_params: dict,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results: list[SentenceResult] = []
    pred_path = out_dir / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for i, case in enumerate(cases, start=1):
            r = backend.predict_one(case)
            results.append(r)
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
            if i % 200 == 0 or i == len(cases):
                print(f"  [{i}/{len(cases)}] {time.perf_counter() - t0:.0f}s", flush=True)
    elapsed = time.perf_counter() - t0

    summary = {
        "normalized": score(results, strict=False),
        "strict": score(results, strict=True),
        "failures": {
            "count": sum(1 for r in results if not r.ok),
            "reasons": _count_reasons(results),
        },
        "latency_ms": {
            "mean": sum(r.latency_ms or 0.0 for r in results) / len(results) if results else None,
            "p50": _percentile([r.latency_ms or 0.0 for r in results], 50),
            "p95": _percentile([r.latency_ms or 0.0 for r in results], 95),
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    meta = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "backend": asdict(backend.info()),
        "cases": case_meta,
        "params": run_params,
        "n_cases": len(cases),
        "elapsed_s": round(elapsed, 2),
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def _count_reasons(results: list[SentenceResult]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in results:
        if r.reason:
            out[r.reason] = out.get(r.reason, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100.0
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def load_predictions(path: Path) -> list[SentenceResult]:
    out: list[SentenceResult] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            out.append(SentenceResult(**json.loads(line)))
    return out
