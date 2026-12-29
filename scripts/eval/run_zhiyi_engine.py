"""知意 C++ 引擎评测：调 zhiyi_eval_harness.exe 跑 compose_lm，汇总成与 Python 路径相同的 summary / run_meta。

用法（仓库根目录；先跑 setup_zhiyi_engine.py 构建 harness，build_cases.py 冻结用例）：
    uv run python scripts/eval/run_zhiyi_engine.py --model 1222 --device cpu --cases full --run engine_1222_cpu
    uv run python scripts/eval/run_zhiyi_engine.py --model 1225 --device cpu --cases full --run engine_1225_cpu
    uv run python scripts/eval/run_zhiyi_engine.py --model 1222 --device dml --cases smoke --run engine_1222_dml

    --model 1222  引擎 deps.lock 锁定的 zhen-feather-1222（输入法实际捆绑版）
    --model 1225  HF 最新 zhen-feather-1225（与 Python 路径同一文件），由 setup 阶段复制进 models/laya_1225/
    --device cpu | dml（dml 已知在组句图上 0xC0000409 崩溃，保留用于复现）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from che_lm.eval.datasets import load_cases  # noqa: E402
from che_lm.eval.metrics import SentenceResult, score  # noqa: E402
from che_lm.eval.runner import _env_snapshot, _latency_block  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "evals" / "zhiyi" / "engine"
HARNESS_EXE = ROOT / "evals" / "zhiyi" / "harness" / "build" / "zhiyi_eval_harness.exe"
MODELS = {
    "1222": ENGINE / "src" / "models" / "laya",
    "1225": ENGINE / "src" / "models" / "laya_1225",
}
ARTIFACTS = ROOT / "evals" / "zhiyi" / "artifacts"
CASES = {
    "smoke": ROOT / "evals" / "rime" / "cases" / "nova_smoke100.json",
    "full": ROOT / "evals" / "rime" / "cases" / "nova_full.json",
}
ENGINE_MANIFEST = ROOT / "evals" / "zhiyi" / "manifests" / "engine.json"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_preds(path: Path) -> list[SentenceResult]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(
                SentenceResult(
                    d["case_id"],
                    d["domain"],
                    d["gold"],
                    d["pred"],
                    d["ok"],
                    d["reason"],
                    d["latency_ms"],
                )
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Zhiyi C++ engine benchmark")
    ap.add_argument("--model", choices=sorted(MODELS), required=True)
    ap.add_argument("--device", choices=["cpu", "dml"], default="cpu")
    ap.add_argument("--cases", choices=sorted(CASES), default="smoke")
    ap.add_argument("--cases-file", type=Path, default=None)
    ap.add_argument("--run", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--beam", type=int, default=8)
    args = ap.parse_args()

    if not HARNESS_EXE.is_file():
        raise SystemExit(
            f"harness not built: {HARNESS_EXE}; run setup_zhiyi_engine.py then build the harness"
        )
    model_dir = MODELS[args.model]
    if not (model_dir / "laya.feather.onnx").is_file():
        raise SystemExit(f"model dir not ready: {model_dir}")
    cases_path = args.cases_file or CASES[args.cases]
    cases, case_meta = load_cases(cases_path)
    if args.limit:
        cases = cases[: args.limit]
    out_dir = ARTIFACTS / args.run
    if (out_dir / "predictions.jsonl").exists():
        raise SystemExit(f"run dir already has results: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"

    # harness 的 stderr 是 JSON 行（loaded / progress / done），最后一条是汇总
    cmd = [
        str(HARNESS_EXE),
        "--model-dir",
        str(model_dir),
        "--cases",
        str(cases_path),
        "--out",
        str(pred_path),
        "--gpu",
        "0" if args.device == "dml" else "-1",
        "--threads",
        str(args.threads),
        "--beam",
        str(args.beam),
    ]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    print("+", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    wall = time.perf_counter() - t0
    stderr_lines = [ln for ln in proc.stderr.splitlines() if ln.startswith("{")]
    if proc.returncode != 0:
        tail = "\n".join(stderr_lines[-3:] + proc.stderr.splitlines()[-5:])
        raise SystemExit(
            f"harness exited {proc.returncode} (0x{proc.returncode & 0xFFFFFFFF:08X}):\n{tail}"
        )
    loaded = json.loads(stderr_lines[0]) if stderr_lines else {}
    done = json.loads(stderr_lines[-1]) if stderr_lines else {}

    results = _load_preds(pred_path)
    if len(results) != len(cases):
        raise SystemExit(f"predictions {len(results)} != cases {len(cases)}")
    reasons: dict[str, int] = {}
    for r in results:
        if r.reason:
            reasons[r.reason] = reasons.get(r.reason, 0) + 1

    eng = (
        json.loads(ENGINE_MANIFEST.read_text(encoding="utf-8")) if ENGINE_MANIFEST.is_file() else {}
    )
    summary = {
        "normalized": score(results, strict=False),
        "strict": score(results, strict=True),
        "failures": {
            "count": sum(1 for r in results if not r.ok),
            "reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        },
        "latency": _latency_block(results),
        "memory": {
            # 峰值 RSS 在子进程里，这里拿不到；用 wall clock 和 harness 自报的 loaded_ms 代替
            "load_ms": round(loaded.get("loaded_ms", 0.0), 1),
            "note": "RSS not captured (child process); see wall_clock_s",
        },
        "wall_clock_s": round(wall, 2),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    meta = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend": {
            "name": "zhiyi-engine",
            "model": f"zhen-feather-{args.model}",
            "graph": loaded.get("onnx"),
            "graph_sha256": _sha256(model_dir / "laya.feather.onnx"),
            "device": args.device,
            "onnxruntime": "1.24.4 (engine third_party, DirectML build)",
            "engine_commit": eng.get("commit"),
            "intra_threads": args.threads,
            "beam": args.beam,
            "lm_weight": 0.5,
            "harness_failed": done.get("failed"),
        },
        "cases": case_meta,
        "params": {
            "model": args.model,
            "device": args.device,
            "limit": args.limit or None,
            "beam": args.beam,
        },
        "environment": _env_snapshot(),
        "n_cases": len(cases),
        "elapsed_s": round(wall, 2),
    }
    (out_dir / "run_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    o = summary["normalized"]["overall"]
    s = summary["strict"]["overall"]
    lat = summary["latency"]
    print(
        f"  SER {o['ser'] * 100:.2f}% (strict {s['ser'] * 100:.2f}%)  "
        f"CER {o['cer'] * 100:.2f}% (strict {s['cer'] * 100:.2f}%)  "
        f"p50 {lat['p50_ms']}ms  p95 {lat['p95_ms']}ms  p99 {lat['p99_ms']}ms  "
        f"wall {wall:.0f}s  failed {summary['failures']['count']}"
    )
    print(f"  artifacts: {out_dir}")


if __name__ == "__main__":
    main()
