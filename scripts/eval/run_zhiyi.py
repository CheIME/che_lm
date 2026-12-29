"""知意模型评测（Python + ONNX Runtime）：按各模型 example.py 的 Composer 跑 compose_lm。

直接照 example.py 的写法加载每个模型的 Composer（不复制实现），逐句回放：
    上文（可选）+ 全拼音节槽 → beam 8 + LM 重排 → top-1 → SER / CER + 延迟 / RSS

用法（仓库根目录；先跑 fetch_zhiyi_models.py 与 build_cases.py）：
    uv run python scripts/eval/run_zhiyi.py --model feather --device cpu --run feather_cpu
    uv run python scripts/eval/run_zhiyi.py --model all --device cpu --run all_cpu
    uv run python scripts/eval/run_zhiyi.py --model mini --device cpu --cases smoke --run mini_smoke
    uv run python scripts/eval/run_zhiyi.py --model feather --device cpu --rerank off --run feather_norerank

    # DirectML 臂：输入法实际用的 GPU 路径（ORT 1.24.4）。与项目 .venv 的 onnxruntime-gpu 冲突，
    # 用 uv 隔离环境跑，不改项目依赖：
    uv run --with onnxruntime-directml==1.24.4 --with tokenizers --with numpy --with psutil ^
        --with opencc-python-reimplemented --no-project --python .venv/Scripts/python.exe ^
        scripts/eval/run_zhiyi.py --model feather --device dml --run feather_dml

参数：
    --model {feather,mini,flash,pumpkin,all}   all 时依次跑四个，各自独立 artifacts 子目录
    --device {cpu,dml,cuda}                    dml = DirectML（隔离环境）；cuda = onnxruntime-gpu 的 CUDA EP，
                                              已知：组句图的 decoder 在 ORT 1.32 CUDA EP 上因 ReduceSum dim=0
                                              失败，只保留用于复现该结论
    --cases {smoke,full} / --cases-file PATH   与 run_eval.py 共用 cases.json
    --run NAME                                 artifacts/<NAME>/；all 时为 artifacts/<NAME>/<model>_<device>/
    --rerank {on,off}                          compose_lm（LM 重排）还是 compose
    --use-context                              把 Nova 的 context 列当上文（默认无上文，与 Rime 对齐）
    --k / --beam                               束宽，默认 8 / 8（example.py 默认）
    --limit N                                  只跑前 N 句
    --threads N                                CPU 臂的 intra_op 线程数（默认 4，与 example.py 一致）
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from che_lm.eval.datasets import EvalCase, load_cases  # noqa: E402
from che_lm.eval.metrics import SentenceResult  # noqa: E402
from che_lm.eval.runner import run_cases  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "evals" / "zhiyi" / "models"
ARTIFACTS = ROOT / "evals" / "zhiyi" / "artifacts"
CASES = {
    "smoke": ROOT / "evals" / "rime" / "cases" / "nova_smoke100.json",
    "full": ROOT / "evals" / "rime" / "cases" / "nova_full.json",
}

# 各模型 example.py 用哪个环境变量定位 onnx 目录；结构族：feather（单文件，Composer 收 session）/ one（读模块级 one）
SPECS = {
    "feather": ("FEATHER_DIR", "feather"),
    "mini": ("MINI_DIR", "feather"),
    "flash": ("FLASH_DIR", "one"),
    "pumpkin": ("PUMPKIN_DIR", "one"),
}

DML_ENV_HINT = (
    "DmlExecutionProvider not available; run in an isolated env:\n"
    "  uv run --with onnxruntime-directml==1.24.4 --with tokenizers --with numpy --with psutil "
    "--with opencc-python-reimplemented --no-project --python .venv/Scripts/python.exe <this script> ..."
)


def load_example(model: str, onnx_dir: Path):
    """把 models/<model>/example.py 加载为模块（吞掉 demo 输出）。"""
    env, family = SPECS[model]
    os.environ[env] = str(onnx_dir)
    src = MODELS_DIR / model / "example.py"
    spec = importlib.util.spec_from_file_location(f"zhiyi_example_{model}", src)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(mod)
    return mod, family


def make_session(onnx_path: Path, device: str, threads: int):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.inter_op_num_threads = 1
    so.intra_op_num_threads = 0 if device in ("cuda", "dml") else threads
    if device == "dml":
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise SystemExit(DML_ENV_HINT)
        so.enable_mem_pattern = False
        providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
    elif device == "cuda":
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise SystemExit("CUDAExecutionProvider not available in this onnxruntime build")
        so.enable_mem_pattern = False
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    else:
        providers = ["CPUExecutionProvider"]
    return ort.InferenceSession(str(onnx_path), so, providers=providers)


def build_composer(model: str, device: str, threads: int):
    """返回 (composer, graph_name, mod)。feather 族通过参数传 session；one 族替换模块变量 one。"""
    onnx_dir = MODELS_DIR / model / "onnx"
    if not onnx_dir.is_dir():
        raise SystemExit(f"{onnx_dir} missing; run scripts/eval/fetch_zhiyi_models.py")
    mod, family = load_example(model, onnx_dir)
    if family == "feather":
        graph = mod.GRAPH
        session = make_session(onnx_dir / graph, device, threads)
        return mod.Composer(str(onnx_dir), session=session, tok=mod.tok), graph, mod
    graph = os.environ.get("GRAPH", "laya.one.next.w8.onnx")
    if device in ("dml", "cuda"):
        mod.one = make_session(onnx_dir / graph, device, threads)
        mod.OUT = [o.name for o in mod.one.get_outputs()]
    return mod.Composer(), graph, mod


def main() -> None:
    ap = argparse.ArgumentParser(description="Zhiyi model benchmark (Python ONNX Runtime)")
    ap.add_argument("--model", default="feather", help="feather|mini|flash|pumpkin|all")
    ap.add_argument("--device", choices=["cpu", "dml", "cuda"], default="cpu")
    ap.add_argument("--cases", choices=sorted(CASES), default="smoke")
    ap.add_argument("--cases-file", type=Path, default=None)
    ap.add_argument("--run", required=True)
    ap.add_argument("--rerank", choices=["on", "off"], default="on")
    ap.add_argument("--use-context", action="store_true")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    models = list(SPECS) if args.model == "all" else [args.model]
    unknown = set(models) - set(SPECS)
    if unknown:
        raise SystemExit(f"unknown model(s): {sorted(unknown)}")

    cases_path = args.cases_file or CASES[args.cases]
    if not cases_path.is_file():
        raise SystemExit(f"cases not found: {cases_path}; run scripts/eval/build_cases.py")
    cases, case_meta = load_cases(cases_path)
    if args.limit:
        cases = cases[: args.limit]
    rerank = args.rerank == "on"

    import onnxruntime as ort

    for model in models:
        out_dir = (
            ARTIFACTS / args.run / f"{model}_{args.device}"
            if args.model == "all"
            else ARTIFACTS / args.run
        )
        if (out_dir / "predictions.jsonl").exists():
            raise SystemExit(f"run dir already has results: {out_dir} (choose another --run)")
        print(f"==== {model} / {args.device} / rerank={args.rerank} / n={len(cases)} ====")
        t0 = time.perf_counter()
        composer, graph, mod = build_composer(model, args.device, args.threads)
        load_ms = (time.perf_counter() - t0) * 1000
        # 预热：让 ORT 完成 lazy init / GPU kernel 编译，不计入逐句延迟
        composer.compose_lm(
            "今天天气很好，我们",
            [("f", "qu"), ("f", "gong"), ("f", "yuan")],
            k=args.k,
            beam=args.beam,
        )
        print(f"  loaded in {load_ms:.0f} ms, graph={graph}, ort={ort.__version__}")

        def predict(case: EvalCase, _composer=composer) -> SentenceResult:
            units = [("f", s) for s in case.syllables]
            ctx = case.context if args.use_context else ""
            t = time.perf_counter()
            try:
                if rerank:
                    out = _composer.compose_lm(ctx, units, k=args.k, beam=args.beam)
                else:
                    out = _composer.compose(ctx, units, k=args.k, beam=args.beam)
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
            if not out:
                return SentenceResult(
                    case.case_id, case.domain, case.sentence, "", False, "empty_compose", ms
                )
            return SentenceResult(case.case_id, case.domain, case.sentence, out[0][0], True, "", ms)

        summary = run_cases(
            predict,
            cases,
            out_dir=out_dir,
            backend_info={
                "name": "zhiyi-onnx",
                "model": model,
                "graph": graph,
                "device": args.device,
                "onnxruntime": ort.__version__,
                "providers": ort.get_available_providers()
                if args.device in ("dml", "cuda")
                else ["CPUExecutionProvider"],
                "intra_op_threads": 0 if args.device in ("dml", "cuda") else args.threads,
                "rerank": rerank,
                "k": args.k,
                "beam": args.beam,
            },
            case_meta=case_meta,
            run_params={
                "model": model,
                "device": args.device,
                "rerank": args.rerank,
                "use_context": args.use_context,
                "k": args.k,
                "beam": args.beam,
                "limit": args.limit or None,
            },
            load_ms=load_ms,
        )
        o = summary["normalized"]["overall"]
        s = summary["strict"]["overall"]
        lat = summary["latency"]
        print(
            f"  SER {o['ser'] * 100:.2f}% (strict {s['ser'] * 100:.2f}%)  "
            f"CER {o['cer'] * 100:.2f}% (strict {s['cer'] * 100:.2f}%)  "
            f"p50 {lat['p50_ms']}ms  p95 {lat['p95_ms']}ms  p99 {lat['p99_ms']}ms  "
            f"peak RSS {summary['memory']['peak_wset_mb']} MB"
        )
        print(f"  artifacts: {out_dir}")
        # 释放上一个模型的 session，避免 all 模式下 GPU 显存累积
        del composer, mod


if __name__ == "__main__":
    main()
