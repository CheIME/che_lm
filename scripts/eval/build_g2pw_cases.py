"""用 G2PW + 复核结果构建新的 Nova benchmark cases（不改原 frozen cases）。

输入：
- 原 frozen cases（含 sentence / syllables / context / domain）
- G2PW 原始标注（`g2pw_reannotate_nova.py` 产物）
- 子代理复核结果（`g2pw_reviewed.json`，覆盖所有 diff case 的逐字 final 读音）

输出：新的 full cases（默认 evals/rime/cases/nova_full_g2pw.json）以及从原 smoke
case_id 列表切出的 smoke cases（若给定）。原文件保持不变。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SYL_RE = re.compile(r"^[a-z]+$")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_syllables(case_id: str, sentence: str, syls: list[str]) -> None:
    if len(syls) != len(sentence):
        raise ValueError(f"{case_id}: syllables len {len(syls)} != sentence len {len(sentence)}")
    for i, (ch, s) in enumerate(zip(sentence, syls, strict=True)):
        if not SYL_RE.match(s):
            raise ValueError(f"{case_id}: bad syllable {s!r} at {i} ({ch})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-cases", type=Path, default=ROOT / "evals/rime/cases/nova_full.json")
    ap.add_argument(
        "--raw", type=Path, default=ROOT / "reports/nova_g2pw/g2pw_raw_annotations.json"
    )
    ap.add_argument("--reviewed", type=Path, default=ROOT / "reports/nova_g2pw/g2pw_reviewed.json")
    ap.add_argument("--diff", type=Path, default=ROOT / "reports/nova_g2pw/g2pw_diff_cases.json")
    ap.add_argument("--out", type=Path, default=ROOT / "evals/rime/cases/nova_full_g2pw.json")
    ap.add_argument("--smoke-base", type=Path, default=ROOT / "evals/rime/cases/nova_smoke100.json")
    ap.add_argument(
        "--smoke-out", type=Path, default=ROOT / "evals/rime/cases/nova_smoke100_g2pw.json"
    )
    args = ap.parse_args()

    base = json.loads(args.base_cases.read_text(encoding="utf-8"))
    raw = json.loads(args.raw.read_text(encoding="utf-8"))
    reviewed = json.loads(args.reviewed.read_text(encoding="utf-8"))
    diff = json.loads(args.diff.read_text(encoding="utf-8"))

    diff_ids = {d["case_id"] for d in diff["diffs"]}
    reviewed_cases = reviewed.get("cases", {})
    missing = diff_ids - set(reviewed_cases)
    extra = set(reviewed_cases) - diff_ids
    if missing:
        raise SystemExit(f"reviewed missing {len(missing)} diff cases, e.g. {sorted(missing)[:5]}")
    if extra:
        print(f"note: reviewed has {len(extra)} extra cases not in diff (ignored)")

    verdicts = Counter()
    final_changes = Counter()
    final_diff_sent = final_diff_pos = 0
    final_changed_vs_g2pw = 0
    final_kept_original_vs_g2pw = 0
    cases_out = []
    for c in base["cases"]:
        cid = c["case_id"]
        sentence = c["sentence"]
        old = list(c["syllables"])
        raw_case = raw["cases"].get(cid)
        if raw_case is not None and raw_case["sentence"] != sentence:
            raise ValueError(f"{cid}: raw sentence mismatch")
        if cid in reviewed_cases:
            rc = reviewed_cases[cid]
            new = list(rc["final"])
            verdicts[rc.get("verdict", "?")] += 1
            g2pw = raw["cases"][cid]["g2pw"]
            for i, (o, n, g) in enumerate(zip(old, new, g2pw, strict=True)):
                if n != o:
                    final_changes[(sentence[i], o, n, g)] += 1
                if n != g:
                    final_changed_vs_g2pw += 1
                if o != g and n == o:
                    final_kept_original_vs_g2pw += 1
            changes = [
                (i, sentence[i], old[i], new[i]) for i in range(len(old)) if old[i] != new[i]
            ]
            if changes:
                final_diff_sent += 1
                final_diff_pos += len(changes)
        else:
            new = old
        validate_syllables(cid, sentence, new)
        c2 = dict(c)
        c2["syllables"] = new
        cases_out.append(c2)

    out_meta = dict(base.get("meta", {}))
    out_meta["annotation"] = {
        "method": "G2PW (che_lm G2PWModel) per-character pinyin, no-tone mainland, then independent review of all differences vs original pypinyin",
        "source_cases": str(args.base_cases),
        "raw_annotations": str(args.raw),
        "reviewed": str(args.reviewed),
        "diff_file": str(args.diff),
        "reviewed_sha256": sha256(args.reviewed),
        "diff_sha256": sha256(args.diff),
        "review_summary": reviewed.get("summary", {}),
        "final_changed_sentences_vs_original": final_diff_sent,
        "final_changed_positions_vs_original": final_diff_pos,
        "final_differs_from_g2pw_positions": final_changed_vs_g2pw,
        "final_kept_original_where_g2pw_differs": final_kept_original_vs_g2pw,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": "scripts/eval/build_g2pw_cases.py",
    }
    out_payload = {"meta": out_meta, "cases": cases_out}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_payload, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size / 1e6:.2f} MB) sha256 {sha256(args.out)}")
    print(
        f"final vs original: changed_sentences={final_diff_sent} changed_positions={final_diff_pos} "
        f"| vs g2pw: differs_positions={final_changed_vs_g2pw} "
        f"kept_original_positions={final_kept_original_vs_g2pw}"
    )
    print("review verdicts:", dict(verdicts))
    print("top final changes (char: original -> final [g2pw] xN):")
    for (ch, o, n, g), cnt in final_changes.most_common(30):
        print(f"  {ch}: {o} -> {n} [g2pw {g}] x{cnt}")

    if args.smoke_base.is_file():
        smoke = json.loads(args.smoke_base.read_text(encoding="utf-8"))
        by_id = {c["case_id"]: c for c in cases_out}
        smoke_cases = [by_id[c["case_id"]] for c in smoke["cases"]]
        smoke_meta = dict(smoke.get("meta", {}))
        smoke_meta["annotation"] = out_meta["annotation"]
        args.smoke_out.write_text(
            json.dumps({"meta": smoke_meta, "cases": smoke_cases}, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"wrote {args.smoke_out} ({len(smoke_cases)} cases) sha256 {sha256(args.smoke_out)}")


if __name__ == "__main__":
    main()
