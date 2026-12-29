"""从 Nova-eval TSV 构建冻结评测用例（cases.json）。

Nova-eval：https://github.com/nova-ime/nova-eval
    列：id / split / domain / sentence / zrm / pinyin / context
    pinyin 列是空格分隔的无调全拼，ü 写作 v。本脚本直接使用该列，不重新标注。

过滤规则（与 README 一致）：
    - 只留纯汉字句（U+4E00–U+9FFF）
    - 至少 5 字
    - 繁体句直接删除（t2s 转换后与原文不同）
    - 音节数必须等于字数，且每个音节合法

用法（仓库根目录）：
    uv run python scripts/eval/build_cases.py                    # 全量 + smoke100
    uv run python scripts/eval/build_cases.py --limit 300        # 只取前 300 句
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from che_lm.eval.datasets import (  # noqa: E402
    load_nova_tsv,
    sample_smoke,
    save_cases,
    sha256_of,
)

NOVA_URL = "https://raw.githubusercontent.com/nova-ime/nova-eval/main/data/nova-eval.tsv"
ROOT = Path(__file__).resolve().parents[2]
CASES_DIR = ROOT / "evals" / "rime" / "cases"


def _download(url: str, dst: Path) -> None:
    import urllib.request

    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"download {url}")
    with urllib.request.urlopen(url, timeout=60) as resp, dst.open("wb") as f:  # noqa: S310
        f.write(resp.read())


def main() -> None:
    ap = argparse.ArgumentParser(description="Build frozen evaluation cases from Nova-eval")
    ap.add_argument(
        "--tsv",
        type=Path,
        default=CASES_DIR / "nova-eval.tsv",
        help="Nova TSV 路径（不存在则下载）",
    )
    ap.add_argument("--out", type=Path, default=CASES_DIR / "nova_full.json")
    ap.add_argument("--smoke-out", type=Path, default=CASES_DIR / "nova_smoke100.json")
    ap.add_argument("--smoke-n", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 句（0=全部）")
    ap.add_argument("--min-len", type=int, default=5)
    args = ap.parse_args()

    if not args.tsv.exists():
        _download(NOVA_URL, args.tsv)
    sha = sha256_of(args.tsv)
    print(f"tsv sha256 {sha}")

    cases, stats = load_nova_tsv(args.tsv, drop_traditional=True, min_len=args.min_len)
    if args.limit:
        cases = cases[: args.limit]
    print(
        f"kept {stats['kept']} / {stats['total_rows']}  "
        f"(traditional {stats['dropped_traditional']}, non-hanzi {stats['dropped_not_pure_hanzi']}, "
        f"short {stats['dropped_too_short']}, syl-mismatch {stats['dropped_syllable_mismatch']}, "
        f"bad-syl {stats['dropped_bad_syllable']})"
    )

    domains = sorted({c.domain for c in cases})
    meta = {
        "source": "nova-eval",
        "url": NOVA_URL,
        "tsv_sha256": sha,
        "tsv_path": str(args.tsv),
        "filters": stats,
        "domains": domains,
        "n_domains": len(domains),
        "min_len": args.min_len,
        "limit": args.limit or None,
    }
    save_cases(cases, args.out, meta)
    print(f"wrote {args.out}  ({len(cases)} cases, {len(domains)} domains)")

    smoke = sample_smoke(cases, n=args.smoke_n)
    smoke_meta = {**meta, "smoke_n": args.smoke_n, "sampled_from": str(args.out)}
    save_cases(smoke, args.smoke_out, smoke_meta)
    print(f"wrote {args.smoke_out}  ({len(smoke)} cases)")


if __name__ == "__main__":
    main()
