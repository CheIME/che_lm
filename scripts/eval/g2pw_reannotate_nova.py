"""用 G2PW 对 Nova-eval 基准逐句重标读音，并与自带 pypinyin 读音做差异清单。

只做逐字读音：输入是汉字句子，G2PW 输出每个汉字的读音，标准化为无调大陆拼音。
不改变句子/上下文/领域；diff 仅用于人工/子代理复核。

用法：
    uv run python scripts/eval/g2pw_reannotate_nova.py \
        --in-cases evals/rime/cases/nova_full.json \
        --raw-out reports/nova_g2pw/g2pw_raw_annotations.json \
        --diff-out reports/nova_g2pw/g2pw_diff_cases.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("HF_HOME", r"D:\huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch  # noqa: E402 需在 onnxruntime 前导入才能用上 CUDA EP

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from che_lm.g2pw import build_converter, is_cjk, normalize_syl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-cases", type=Path, required=True)
    ap.add_argument("--raw-out", type=Path, required=True)
    ap.add_argument("--diff-out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    payload = json.loads(args.in_cases.read_text(encoding="utf-8"))
    cases = payload["cases"]
    if args.limit:
        cases = cases[: args.limit]
    print(f"cases: {len(cases)}")

    use_cuda = not args.cpu and torch.cuda.is_available()
    conv = build_converter(
        model_dir=str(ROOT / "G2PWModel"), use_cuda=use_cuda, batch_size=args.batch_size
    )
    t0 = time.perf_counter()
    raw_out: dict[str, dict] = {}
    diffs: list[dict] = []
    n_same_sent = n_diff_sent = n_diff_pos = n_pos = 0
    bad = []
    triple = Counter()
    for start in range(0, len(cases), args.batch_size):
        batch = cases[start : start + args.batch_size]
        raws = conv([c["sentence"] for c in batch])
        if len(raws) != len(batch):
            raise RuntimeError("g2pW returned unexpected batch size")
        for c, raw in zip(batch, raws, strict=True):
            sent = c["sentence"]
            if len(raw) != len(sent):
                bad.append((c["case_id"], sent, len(raw), len(sent)))
                continue
            pys: list[str] = []
            for ch, py in zip(sent, raw, strict=True):
                if is_cjk(ch):
                    pys.append(normalize_syl(ch, py))
                else:
                    pys.append("-")
            original = list(c["syllables"])
            if len(original) != len(sent):
                bad.append((c["case_id"], "original_len", len(original), len(sent)))
                continue
            raw_out[c["case_id"]] = {
                "sentence": sent,
                "original": original,
                "g2pw": pys,
            }
            n_pos += len(sent)
            items = []
            for i, (ch, o, g) in enumerate(zip(sent, original, pys, strict=True)):
                if o != g:
                    items.append({"index": i, "char": ch, "original": o, "g2pw": g})
                    triple[(ch, o, g)] += 1
            n_diff_pos += len(items)
            if items:
                n_diff_sent += 1
                diffs.append(
                    {
                        "case_id": c["case_id"],
                        "domain": c.get("domain", ""),
                        "sentence": sent,
                        "context": c.get("context", ""),
                        "original": original,
                        "g2pw": pys,
                        "diffs": items,
                    }
                )
            else:
                n_same_sent += 1
        done = min(start + args.batch_size, len(cases))
        if done % 1024 == 0 or done == len(cases):
            print(f"  {done}/{len(cases)}  {time.perf_counter() - t0:.1f}s", flush=True)

    args.raw_out.parent.mkdir(parents=True, exist_ok=True)
    args.diff_out.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "source_cases": str(args.in_cases),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "g2pw_model_dir": str(ROOT / "G2PWModel"),
        "g2pw_device": "cuda" if use_cuda else "cpu",
        "batch_size": args.batch_size,
        "n_cases": len(raw_out),
        "normalize": "no-tone mainland pinyin (normalize_syl), u:->v",
        "not_reviewed_yet": True,
    }
    args.raw_out.write_text(
        json.dumps({"meta": meta, "cases": raw_out}, ensure_ascii=False), encoding="utf-8"
    )
    args.diff_out.write_text(
        json.dumps(
            {
                "meta": meta,
                "summary": {
                    "n_sentences": len(cases),
                    "same_sentences": n_same_sent,
                    "different_sentences": n_diff_sent,
                    "total_char_positions": n_pos,
                    "different_char_positions": n_diff_pos,
                },
                "top_char_changes": [
                    {"char": ch, "original": o, "g2pw": g, "count": n}
                    for (ch, o, g), n in triple.most_common(60)
                ],
                "diffs": diffs,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"wrote {args.raw_out} ({args.raw_out.stat().st_size / 1e6:.2f} MB)")
    print(f"wrote {args.diff_out} ({args.diff_out.stat().st_size / 1e6:.2f} MB)")
    print(
        f"same_sentences={n_same_sent} different_sentences={n_diff_sent} "
        f"different_positions={n_diff_pos}/{n_pos} ({n_diff_pos / n_pos * 100:.3f}%)"
    )
    if bad:
        print("BAD:", bad[:10], "total", len(bad))
    print("top char changes:")
    for (ch, o, g), n in triple.most_common(20):
        print(f"  {ch}: {o} -> {g}  x{n}")
    if diffs:
        print("sample diffs:")
        for d in diffs[:5]:
            print(f"  [{d['case_id']}] {d['sentence']}")
            print("    ", [(x["char"], x["original"], x["g2pw"]) for x in d["diffs"]])


if __name__ == "__main__":
    main()
