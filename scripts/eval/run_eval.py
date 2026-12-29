"""跑评测：用例 → Rime 后端 → artifacts/<run>/predictions.jsonl + summary.json。

用法（仓库根目录，先跑 setup_rime_runtime.py 与 build_cases.py）：
    uv run python scripts/eval/run_eval.py --cases smoke --run smoke_baseline
    uv run python scripts/eval/run_eval.py --cases full  --run full_v1 --sep apostrophe
    uv run python scripts/eval/run_eval.py --cases full  --run full_v1_keys --input-mode keypress

隔离保证：所有路径固定在 evals/rime/ 下，不扫描系统目录、不读 %APPDATA%\\Rime。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from che_lm.eval.backends.rime import RimeBackend  # noqa: E402
from che_lm.eval.datasets import load_cases  # noqa: E402
from che_lm.eval.runner import run_cases  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "evals" / "rime"
CASES = {
    "smoke": RT / "cases" / "nova_smoke100.json",
    "full": RT / "cases" / "nova_full.json",
}


def _check_isolation() -> None:
    """断言隔离区就位，且路径都在仓库内。"""
    manifest = RT / "manifests" / "runtime.json"
    if not manifest.is_file():
        raise SystemExit("runtime not ready; run scripts/eval/setup_rime_runtime.py first")
    for p in (RT / "bin" / "rime.dll", RT / "shared", RT / "user"):
        if not p.exists():
            raise SystemExit(f"missing {p}; rerun setup")
    rt_resolved = RT.resolve()
    for p in (RT / "bin" / "rime.dll", RT / "shared", RT / "user"):
        if rt_resolved not in p.resolve().parents:
            raise SystemExit(f"path escapes runtime dir: {p}")


def _fmt_block(title: str, block: dict) -> list[str]:
    cer = block["cer"]
    return [
        f"  {title}",
        f"    n={block['n']}  correct={block['correct']}",
        f"    SER = {block['ser'] * 100:.2f}%  (95% CI {block['ser_ci95'][0] * 100:.1f}–{block['ser_ci95'][1] * 100:.1f})",
        f"    CER = {cer * 100:.2f}%  (edits {block['edits']} / chars {block['chars']})",
        f"    CER(mean of sentences) = {block['cer_mean_of_sentences'] * 100:.2f}%",
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Rime sentence benchmark")
    ap.add_argument("--cases", choices=sorted(CASES), default="smoke")
    ap.add_argument("--cases-file", type=Path, default=None, help="自定义 cases.json 路径")
    ap.add_argument("--run", required=True, help="运行名，决定 artifacts/<run>/")
    ap.add_argument("--schema", default="rime_frost")
    ap.add_argument("--input-mode", choices=["set_input", "keypress"], default="set_input")
    ap.add_argument("--final", choices=["menu", "commit"], default="menu")
    ap.add_argument("--sep", choices=["contiguous", "apostrophe"], default="contiguous")
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 句（0=全部）")
    ap.add_argument("--out-root", type=Path, default=RT / "artifacts")
    args = ap.parse_args()

    _check_isolation()
    cases_path = args.cases_file or CASES[args.cases]
    if not cases_path.is_file():
        raise SystemExit(f"cases not found: {cases_path}; run scripts/eval/build_cases.py")
    cases, case_meta = load_cases(cases_path)
    if args.limit:
        cases = cases[: args.limit]
    print(f"cases: {cases_path.name}  n={len(cases)}")

    out_dir = args.out_root / args.run
    if out_dir.exists() and (out_dir / "predictions.jsonl").exists():
        raise SystemExit(f"run dir already has results: {out_dir} (choose another --run)")

    backend = RimeBackend(
        rime_dll=RT / "bin" / "rime.dll",
        shared_dir=RT / "shared",
        user_dir=RT / "user",
        schema_id=args.schema,
        input_mode=args.input_mode,
        final=args.final,
        sep=args.sep,
    )
    run_params = {
        "schema": args.schema,
        "input_mode": args.input_mode,
        "final": args.final,
        "sep": args.sep,
        "limit": args.limit or None,
    }
    try:
        print("initializing librime (first run deploys dictionaries, ~20s)...")
        backend.initialize()
        info = backend.info()
        summary = run_cases(
            backend.predict_one,
            cases,
            out_dir=out_dir,
            backend_info={"name": info.name, "version": info.version, **(info.detail or {})},
            case_meta=case_meta,
            run_params=run_params,
        )
    finally:
        backend.close()

    print()
    print("==== normalized (她/它→他, 的/地→的, 其它→其他) ====")
    print("\n".join(_fmt_block("overall", summary["normalized"]["overall"])))
    print("==== strict ====")
    print("\n".join(_fmt_block("overall", summary["strict"]["overall"])))
    fails = summary["failures"]
    print(f"==== failures: {fails['count']}  {fails['reasons']} ====")
    lat = summary["latency_ms"]
    print(
        f"==== latency: mean {lat['mean']:.1f}ms  p50 {lat['p50']:.1f}ms  p95 {lat['p95']:.1f}ms ===="
    )
    print(f"artifacts: {out_dir}")


if __name__ == "__main__":
    main()
