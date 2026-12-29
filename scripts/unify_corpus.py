"""统一 clean_v2 + clean_v3 到 v2 训练格式（规则见 che_lm.unify / reports/v2_data_plan.md §3.1）。

用法：
  uv run python scripts/unify_corpus.py                      # data/clean_v2 + data/clean_v3 -> data/unified
  uv run python scripts/unify_corpus.py --dry-run 20000      # 每源最多读 2 万行，只打印统计，不写文件
  uv run python scripts/unify_corpus.py --sources mnbvc_subtitle --in-dir data/clean_v3 --dry-run 5000
"""

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from che_lm.unify import LEN_BUCKETS, Unifier

DEFAULT_IN_DIRS = ("data/clean_v2", "data/clean_v3")
DEFAULT_OUT_DIR = "data/unified"


def iter_rows(in_dirs: list[str], sources: set[str] | None):
    """按目录顺序、分片名顺序、行顺序产出 (text, source)。"""
    for in_dir in in_dirs:
        shards = sorted(Path(in_dir).glob("shard_*.parquet"))
        if not shards:
            raise FileNotFoundError(f"{in_dir} 下没有 shard_*.parquet")
        for shard in shards:
            pf = pq.ParquetFile(shard)
            columns = [c for c in ("text", "source") if c in pf.schema_arrow.names]
            for batch in pf.iter_batches(batch_size=65536, columns=columns):
                data = batch.to_pydict()
                texts = data["text"]
                srcs = data.get("source") or ["unknown"] * len(texts)
                yield from zip(texts, srcs, strict=True)


def flush_shard(
    out_dir: Path, shard_idx: int, texts: list[str], sources: list[str], doc_ids: list[int]
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pa.table(
        {
            "text": pa.array(texts, pa.string()),
            "source": pa.array(sources, pa.string()),
            "doc_id": pa.array(doc_ids, pa.int64()),
        }
    )
    tmp = out_dir / f"shard_{shard_idx:04d}.parquet.tmp"
    final = out_dir / f"shard_{shard_idx:04d}.parquet"
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(final)
    return final


def print_summary(unifier: Unifier) -> None:
    stats = unifier.stats
    total_rows = max(1, stats.out_rows)
    print(
        f"输入 {stats.in_rows:,} 行 / {stats.in_chars:,} 字 -> 输出 {stats.out_rows:,} 行 / "
        f"{stats.out_chars:,} 字（保留 {stats.out_chars / max(1, stats.in_chars) * 100:.2f}% 字符）"
    )
    dup_rows = sum(s.dup for s in stats.sources.values())
    dup_chars = sum(s.dup_chars for s in stats.sources.values())
    print(f"  去重删除 {dup_rows:,} 行 / {dup_chars:,} 字")
    if stats.cross_dup:
        print(
            "  跨源重复 Top 5: "
            + ", ".join(f"{a}<->{b} {n:,}" for (a, b), n in stats.cross_dup.most_common(5))
        )
    header = (
        f"{'source':16s} {'in_rows':>9s} {'out_rows':>9s} {'out_chars':>12s} {'rows%':>6s} {'chars%':>7s}"
        f" | {'shortK':>7s} {'shortD':>7s} {'long':>7s} {'dup':>7s} {'endPunct':>8s}"
    )
    print(header)
    for name, s in sorted(stats.sources.items()):
        print(
            f"{name:16s} {s.in_rows:9,d} {s.out_rows:9,d} {s.out_chars:12,d} "
            f"{s.out_rows / total_rows * 100:5.1f}% {s.out_chars / max(1, stats.out_chars) * 100:6.1f}% | "
            f"{s.short_kept:7,d} {s.short_drop:7,d} {s.long_rows:7,d} {s.dup:7,d} "
            f"{s.final_punct / max(1, s.out_rows) * 100:7.1f}%"
        )
    labels = [f"{lo}-{hi}" if hi < (1 << 30) else f"{lo}+" for lo, hi in LEN_BUCKETS]
    hist = [0] * len(LEN_BUCKETS)
    for s in stats.sources.values():
        for i, v in enumerate(s.len_hist):
            hist[i] += v
    print(
        "长度分布（全部输出行）: "
        + ", ".join(
            f"{lab} {v / total_rows * 100:.1f}%" for lab, v in zip(labels, hist, strict=True)
        )
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="统一 clean_v2/clean_v3 到 v2 训练格式")
    parser.add_argument(
        "--in-dir", action="append", default=None, help="输入目录，可重复；默认 clean_v2 + clean_v3"
    )
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--min-cjk", type=int, default=4, help="短行最少汉字数，少于此值丢弃")
    parser.add_argument("--shard-size", type=int, default=50_000)
    parser.add_argument("--sources", nargs="*", default=None, help="只处理这些来源")
    parser.add_argument(
        "--dry-run", type=int, default=0, metavar="N", help="每源最多读 N 行，不写文件"
    )
    args = parser.parse_args()
    if args.shard_size < 1:
        parser.error("--shard-size 必须 >= 1")
    return args


def main() -> None:
    args = parse_args()
    in_dirs = args.in_dir or list(DEFAULT_IN_DIRS)
    wanted = set(args.sources) if args.sources else None
    per_source_budget: dict[str, int] = {}
    unifier = Unifier(min_cjk=args.min_cjk)
    out_dir = Path(args.out_dir)
    shard_texts: list[str] = []
    shard_sources: list[str] = []
    shard_docs: list[int] = []
    shard_idx = 0

    pbar = tqdm(desc="统一语料", unit="行", disable=args.dry_run > 0)
    for text, source in iter_rows(in_dirs, wanted):
        if not text:
            continue
        if wanted is not None and source not in wanted:
            continue
        if args.dry_run > 0:
            used = per_source_budget.get(source, 0)
            if used >= args.dry_run:
                continue
            per_source_budget[source] = used + 1
        pbar.update(1)
        for piece, doc_id in unifier.process(text, source):
            shard_texts.append(piece)
            shard_sources.append(source)
            shard_docs.append(doc_id)
            if len(shard_texts) >= args.shard_size:
                if args.dry_run == 0:
                    flush_shard(out_dir, shard_idx, shard_texts, shard_sources, shard_docs)
                shard_idx += 1
                shard_texts.clear()
                shard_sources.clear()
                shard_docs.clear()
    pbar.close()

    if shard_texts and args.dry_run == 0:
        flush_shard(out_dir, shard_idx, shard_texts, shard_sources, shard_docs)

    print_summary(unifier)
    if args.dry_run == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        stats_path = out_dir / "stats.json"
        stats_path.write_text(
            json.dumps(
                {
                    "args": {
                        "in_dirs": in_dirs,
                        "out_dir": str(out_dir),
                        "min_cjk": args.min_cjk,
                        "shard_size": args.shard_size,
                        "shards": shard_idx + (1 if shard_texts else 0),
                    },
                    **unifier.stats.to_dict(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"分片与统计已写入 {out_dir}（{stats_path.name}）")


if __name__ == "__main__":
    main()
