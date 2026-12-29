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


def _write_patch(gram_language: str | None, use_context: bool) -> None:
    """按 (gram, use_context) 组合写 rime_frost.custom.yaml；内容变了就删 build 触发重新部署。

    contextual_suggestions 必须显式开：Rime 默认不读 commit_history，上文臂不开它等于没上文。
    gram 配置与 rime-schema-compare 的白霜 + 万象 gram 一致（non_collocation/collocation 惩罚）。
    """
    import shutil

    lines = [
        "# 评测补丁（由 scripts/eval/run_eval.py 生成，勿手改）",
        "# 目的：禁用用户词库，保证逐句确定性；组句参数与 rime-schema-compare 默认一致。",
        "patch:",
        "  translator/enable_user_dict: false",
        "  translator/max_sentences: 3",
        "  translator/max_homophones: 8",
    ]
    if use_context:
        lines.append("  translator/contextual_suggestions: true")
    if gram_language:
        lines += [
            "  grammar:",
            f"    language: {gram_language}",
            "    collocation_max_length: 5",
            "    collocation_min_length: 2",
            "    non_collocation_penalty: -4",
            "    collocation_penalty: -14",
        ]
    patch = "\n".join(lines) + "\n"
    custom = RT / "user" / "rime_frost.custom.yaml"
    changed = custom.read_text(encoding="utf-8") != patch if custom.is_file() else True
    if changed:
        custom.write_text(patch, encoding="utf-8")
        build = RT / "user" / "build"
        if build.exists():
            shutil.rmtree(build)
        print(f"[patch] gram={gram_language} context={use_context} -> redeploy")


def _install_gram(gram_src: Path) -> str:
    """复制 .gram 进隔离 user 目录，返回 language 名（文件 stem）。"""
    import shutil

    gram_src = Path(gram_src)
    if not gram_src.is_file():
        raise SystemExit(f"gram file not found: {gram_src}")
    dst = RT / "user" / gram_src.name
    if not dst.is_file() or dst.stat().st_size != gram_src.stat().st_size:
        shutil.copy2(gram_src, dst)
        print(f"[gram] copied {gram_src} -> {dst}")
    return dst.stem


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Rime sentence benchmark")
    ap.add_argument("--cases", choices=sorted(CASES), default="smoke")
    ap.add_argument("--cases-file", type=Path, default=None, help="自定义 cases.json 路径")
    ap.add_argument("--run", required=True, help="运行名，决定 artifacts/<run>/")
    ap.add_argument("--schema", default="rime_frost")
    ap.add_argument("--input-mode", choices=["set_input", "keypress"], default="set_input")
    ap.add_argument("--final", choices=["menu", "commit"], default="menu")
    ap.add_argument("--sep", choices=["contiguous", "apostrophe"], default="contiguous")
    ap.add_argument(
        "--use-context",
        action="store_true",
        help="把 Nova 的 context 列作为上文先 commit 进 session",
    )
    ap.add_argument(
        "--gram",
        type=Path,
        default=None,
        help="挂 n-gram 语言模型（.gram 文件路径）。会改写 rime_frost.custom.yaml 并重新部署，"
        "不同 gram 配置的 run 必须串行、各用独立 --run",
    )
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

    gram_name = _install_gram(args.gram) if args.gram is not None else None
    _write_patch(gram_name, args.use_context)

    backend = RimeBackend(
        rime_dll=RT / "bin" / "rime.dll",
        shared_dir=RT / "shared",
        user_dir=RT / "user",
        schema_id=args.schema,
        input_mode=args.input_mode,
        final=args.final,
        sep=args.sep,
        use_context=args.use_context,
    )
    run_params = {
        "schema": args.schema,
        "input_mode": args.input_mode,
        "final": args.final,
        "sep": args.sep,
        "use_context": args.use_context,
        "gram": gram_name,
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
    lat = summary["latency"]
    mem = summary["memory"]
    print(
        f"==== latency: mean {lat['mean_ms']:.1f}ms  p50 {lat['p50_ms']:.1f}ms  "
        f"p95 {lat['p95_ms']:.1f}ms  p99 {lat['p99_ms']:.1f}ms  "
        f"peak RSS {mem['peak_wset_mb']:.0f}MB  load {mem['load_ms']:.0f}ms ===="
    )
    print(f"artifacts: {out_dir}")


if __name__ == "__main__":
    main()
