"""为 chelm 评测生成不同音节切分：Rime、金标、我们 PinyinSegmenter 的 Top-1。

Rime 的音节切分取自 librime 的 `composition.preedit`（rime_frost 全拼方案会显示空格分隔的音节，
如 `hu nan yong xing`）。输出 JSON：
    {"meta": {...}, "cases": {"<case_id>": {"gold": [...], "rime": [...], "ours_top1": [...]}}}

用法（仓库根目录，先跑 setup_rime_runtime.py / build_cases.py）：
    uv run python scripts/eval/build_chelm_segmentations.py --cases full
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_eval import RT, _install_gram, _write_patch  # noqa: E402

from che_lm.eval.backends.rime import RimeBackend, RimeContext  # noqa: E402
from che_lm.eval.datasets import load_cases  # noqa: E402
from che_lm.segmenter import PinyinSegmenter  # noqa: E402
from che_lm.vocab import Vocab  # noqa: E402

CASES = {
    "smoke": RT / "cases" / "nova_smoke100.json",
    "full": RT / "cases" / "nova_full.json",
}
DEFAULT_GRAM = Path.home() / "AppData" / "Roaming" / "Rime" / "wanxiang-lts-zh-hans.gram"


def rime_preedit(be: RimeBackend, raw: str) -> tuple[str, str]:
    """返回 (preedit, top1 候选)；preedit 是 Rime 当前切分的音节串（空格分隔）。"""
    session = be._create_session()
    if not session:
        return "", ""
    try:
        if not be._select_schema(session, be.schema_id.encode("utf-8")):
            return "", ""
        if not be._set_input(session, raw.encode("utf-8")):
            return "", ""
        ctx = RimeContext()
        ctx.data_size = ctypes.sizeof(RimeContext) - ctypes.sizeof(ctypes.c_int)
        if not be._get_context(session, ctypes.byref(ctx)):
            return "", ""
        try:
            pre = (
                ctx.composition.preedit.decode("utf-8", errors="replace")
                if ctx.composition.preedit
                else ""
            )
            top = ""
            if ctx.menu.num_candidates > 0 and ctx.menu.candidates:
                c = ctx.menu.candidates[0]
                top = c.text.decode("utf-8", errors="replace") if c.text else ""
            return pre, top
        finally:
            be._free_context(ctypes.byref(ctx))
    finally:
        be._destroy_session(session)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", choices=sorted(CASES), default="full")
    ap.add_argument("--cases-file", type=Path, default=None)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "evals" / "chelm" / "seg" / "nova_full_segmentations.json",
    )
    ap.add_argument("--rime-gram", type=Path, default=DEFAULT_GRAM)
    ap.add_argument(
        "--rime-base", action="store_true", help="不挂 gram，用 rime_frost 裸配取音节切分"
    )
    ap.add_argument("--vocab", type=Path, default=ROOT / "data" / "vocab.json")
    args = ap.parse_args()

    cases_path = args.cases_file or CASES[args.cases]
    cases, case_meta = load_cases(cases_path)
    vocab = Vocab.load(args.vocab)
    seg = PinyinSegmenter(vocab, max_len=32)

    # 确保隔离运行时的 patch 与本次 Rime 配置一致
    gram_name = None
    if not args.rime_base:
        if not args.rime_gram.is_file():
            raise SystemExit(f"gram not found: {args.rime_gram}")
        gram_name = _install_gram(args.rime_gram)
    _write_patch(gram_name, False)

    be = RimeBackend(
        rime_dll=RT / "bin" / "rime.dll",
        shared_dir=RT / "shared",
        user_dir=RT / "user",
        schema_id="rime_frost",
        input_mode="set_input",
        final="menu",
        sep="contiguous",
        use_context=False,
    )
    be.initialize()

    out: dict[str, dict] = {}
    rime_bad = 0
    ours_none = 0
    stats = {
        "n": len(cases),
        "gold_eq_rime": 0,
        "gold_eq_ours1": 0,
        "gold_in_ours3": 0,
        "rime_eq_ours1": 0,
    }
    boundary_err_rime = 0
    boundary_err_ours1 = 0
    diff_examples: list[tuple[str, str, str, str, str]] = []
    try:
        for c in cases:
            raw = c.input_string("contiguous")
            gold = list(c.syllables)
            paths = seg.segment(raw, top_k=3)
            ours1 = list(paths[0][0]) if paths else []
            ours3 = [list(p[0]) for p in paths]
            pre, rtop = rime_preedit(be, raw)
            rime = pre.split()
            ok_join = "".join(rime) == raw and len(rime) > 0
            if not ok_join:
                rime_bad += 1
                rime = []
            if not ours1:
                ours_none += 1
            stats["gold_eq_rime"] += int(rime == gold)
            stats["gold_eq_ours1"] += int(ours1 == gold)
            stats["gold_in_ours3"] += int(any(p == gold for p in ours3))
            stats["rime_eq_ours1"] += int(rime == ours1)
            boundary_err_rime += int(rime != gold)
            boundary_err_ours1 += int(ours1 != gold)
            if rime != gold and len(diff_examples) < 15:
                diff_examples.append(
                    (c.case_id, " ".join(gold), " ".join(rime), " ".join(ours1), c.sentence)
                )
            out[c.case_id] = {"gold": gold, "rime": rime, "rime_top1": rtop, "ours_top1": ours1}
    finally:
        be.close()

    payload = {
        "meta": {
            "cases_path": str(cases_path),
            "n_cases": len(cases),
            "rime_schema": "rime_frost",
            "rime_gram": gram_name,
            "mode": "base" if args.rime_base else "wanxiang",
            "cases_meta": case_meta,
        },
        "cases": out,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")
    print(f"stats: {json.dumps(stats, ensure_ascii=False)}")
    print(f"rime invalid/preedit-empty: {rime_bad}; ours_top1 empty: {ours_none}")
    for cid, g, r, o, sent in diff_examples:
        print(f"  [{cid}] {sent}\n    gold: {g}\n    rime: {r}\n    ours1:{o}")


if __name__ == "__main__":
    main()
