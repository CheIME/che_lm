"""che_lm v1 评测：cuda / cpu（PyTorch bf16 autocast）、npu / igpu（OpenVINO bf16）。

用法（仓库根目录）：
    uv run python scripts/eval/run_chelm.py --device cuda --cases full --run chelm_cuda
    uv run python scripts/eval/run_chelm.py --device cpu  --cases full --run chelm_cpu
    uv run python scripts/eval/run_chelm.py --device npu  --cases full --run chelm_npu
    uv run python scripts/eval/run_chelm.py --device igpu --cases full --run chelm_igpu
    uv run python scripts/eval/run_chelm.py --device all  --cases smoke --run chelm_smoke_all

参数：
    --device {cuda,cpu,npu,igpu,all}   all 时依次跑四个，各自 artifacts/<run>/<device>/
    --cases {smoke,full} / --cases-file PATH
    --run NAME
    --ckpt PATH           默认 checkpoints/best.pt
    --vocab PATH          默认 data/vocab.json
    --use-context         把 Nova 的 context 当上文（默认无上文，与 Rime / 知意对齐）
    --beam / --seg-top-k  束宽 / 音节切分路径数，默认 8 / 3（cli_ime.py 默认）
    --seg-file PATH       可选：显式音节切分 JSON（build_chelm_segmentations.py 的产物）
    --seg-key NAME        与 --seg-file 配合：使用其中哪个切分（rime / ours_top1 / gold）
    --limit N
    --export-dir DIR      OpenVINO 的 ONNX 与编译缓存，默认 exports/eval

口径：
    - backbone 精度统一 bf16；embedder / lm_head / 同音 mask 在 PyTorch fp32。
    - max_py_len 取自检查点配置（v1 为 16、v2 为 32）：超过上限的句子记 skip_too_long
      （不出候选），不计入 SER/CER 分母，summary 里单列数量。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from che_lm.eval.chelm import build_runner  # noqa: E402
from che_lm.eval.datasets import EvalCase, load_cases  # noqa: E402
from che_lm.eval.metrics import SentenceResult  # noqa: E402
from che_lm.eval.runner import run_cases  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "evals" / "chelm" / "artifacts"
CASES = {
    "smoke": ROOT / "evals" / "rime" / "cases" / "nova_smoke100.json",
    "full": ROOT / "evals" / "rime" / "cases" / "nova_full.json",
}
DEVICES = ("cuda", "cpu", "npu", "igpu")


def main() -> None:
    ap = argparse.ArgumentParser(description="che_lm v1 benchmark across devices (bf16)")
    ap.add_argument("--device", default="cpu", help="cuda|cpu|npu|igpu|all")
    ap.add_argument("--cases", choices=sorted(CASES), default="smoke")
    ap.add_argument("--cases-file", type=Path, default=None)
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", type=Path, default=ROOT / "checkpoints" / "best.pt")
    ap.add_argument("--vocab", type=Path, default=ROOT / "data" / "vocab.json")
    ap.add_argument("--use-context", action="store_true")
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--seg-top-k", type=int, default=3)
    ap.add_argument(
        "--seg-file",
        type=Path,
        default=None,
        help="显式音节切分 JSON（build_chelm_segmentations.py 产物）",
    )
    ap.add_argument(
        "--seg-key", default="rime", help="--seg-file 中使用的切分键：rime / ours_top1 / gold"
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--export-dir", type=Path, default=ROOT / "exports" / "eval")
    args = ap.parse_args()

    devices = list(DEVICES) if args.device == "all" else [args.device]
    unknown = set(devices) - set(DEVICES)
    if unknown:
        raise SystemExit(f"unknown device(s): {sorted(unknown)}")
    if not args.ckpt.is_file():
        raise SystemExit(f"ckpt not found: {args.ckpt}")
    cases_path = args.cases_file or CASES[args.cases]
    cases, case_meta = load_cases(cases_path)
    if args.limit:
        cases = cases[: args.limit]
    seg_map: dict[str, list[str]] | None = None
    if args.seg_file is not None:
        payload = json.loads(args.seg_file.read_text(encoding="utf-8"))
        seg_map = {cid: item[args.seg_key] for cid, item in payload["cases"].items()}

    for dev in devices:
        out_dir = ARTIFACTS / args.run / dev if args.device == "all" else ARTIFACTS / args.run
        if (out_dir / "predictions.jsonl").exists():
            raise SystemExit(f"run dir already has results: {out_dir}")
        print(f"==== che_lm v1 / {dev} / n={len(cases)} ====", flush=True)
        t0 = time.perf_counter()
        runner, info = build_runner(
            args.ckpt,
            args.vocab,
            dev,
            export_dir=args.export_dir,
            beam=args.beam,
            seg_top_k=args.seg_top_k,
        )
        load_ms = (time.perf_counter() - t0) * 1000
        ex_info = info["executor"]
        prec = ex_info.get("precision_hint") or ex_info.get("dtype") or "?"
        print(
            f"  backbone precision: {prec}"
            + ("" if prec == "bf16" else "  (bf16 requested; device fallback)")
        )
        # 预热：首句走完设备初始化 / kernel 编译 / OpenVINO 编译缓存命中
        runner.predict("", "jintiantianqibucuo")
        print(f"  loaded in {load_ms:.0f} ms  {info['executor']}", flush=True)

        skipped_too_long = 0

        def predict(case: EvalCase, _runner=runner) -> SentenceResult:
            nonlocal skipped_too_long
            tokens = seg_map.get(case.case_id) if seg_map is not None else None
            n_syl = len(tokens) if tokens is not None else len(case.syllables)
            if n_syl > _runner.cfg.max_py_len:
                skipped_too_long += 1
                return SentenceResult(
                    case.case_id, case.domain, case.sentence, "", False, "skip_too_long"
                )
            raw = " ".join(tokens) if tokens is not None else case.input_string("contiguous")
            ctx = case.context if args.use_context else ""
            t = time.perf_counter()
            try:
                cands = _runner.predict(ctx, raw, top_k=1)
            except Exception as e:  # noqa: BLE001
                return SentenceResult(
                    case.case_id,
                    case.domain,
                    case.sentence,
                    "",
                    False,
                    f"exception:{type(e).__name__}",
                )
            ms = (time.perf_counter() - t) * 1000.0
            if not cands:
                return SentenceResult(
                    case.case_id, case.domain, case.sentence, "", False, "no_candidates", ms
                )
            return SentenceResult(
                case.case_id, case.domain, case.sentence, cands[0][0], True, "", ms
            )

        summary = run_cases(
            predict,
            cases,
            out_dir=out_dir,
            backend_info={
                "name": "che_lm-v1",
                "device": dev,
                "precision": f"{ex_info.get('precision_hint') or ex_info.get('dtype')} (backbone); fp32 embedder/lm_head/mask",
                **info,
            },
            case_meta=case_meta,
            run_params={
                "device": dev,
                "use_context": args.use_context,
                "beam": args.beam,
                "seg_top_k": args.seg_top_k,
                "seg_file": str(args.seg_file) if args.seg_file is not None else None,
                "seg_key": args.seg_key if args.seg_file is not None else None,
                "ckpt": str(args.ckpt),
                "ckpt_epoch": info.get("epoch"),
                "limit": args.limit or None,
            },
            load_ms=load_ms,
        )
        # run_cases 把 skip_too_long 记成失败；这里把"太长"和"真失败"分开报
        reasons = summary["failures"]["reasons"]
        n_skip = reasons.get("skip_too_long", 0)
        real_fail = summary["failures"]["count"] - n_skip
        o = summary["normalized"]["overall"]
        s = summary["strict"]["overall"]
        lat = summary["latency"]
        print(
            f"  SER {o['ser'] * 100:.2f}% (strict {s['ser'] * 100:.2f}%)  "
            f"CER {o['cer'] * 100:.2f}% (strict {s['cer'] * 100:.2f}%)  "
            f"p50 {lat['p50_ms']}ms  p95 {lat['p95_ms']}ms  p99 {lat['p99_ms']}ms  "
            f"peak RSS {summary['memory']['peak_wset_mb']} MB"
        )
        print(
            f"  skipped_too_long(>{runner.cfg.max_py_len} syl): {n_skip}  real failures: {real_fail}"
        )
        if real_fail:
            print(f"  failure reasons: {reasons}")
        print(f"  artifacts: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
