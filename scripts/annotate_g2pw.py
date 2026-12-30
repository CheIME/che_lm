import argparse
import hashlib
import json
import re
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

# 先导入 torch，方便 Windows 下提前加载 CUDA 运行时环境（必须早于 onnxruntime）
import torch  # isort: skip
import onnxruntime as ort
from g2pw import G2PWConverter
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from che_lm.g2pw import CachedWordTokenizer, FastG2PWConverter, is_cjk, normalize_syl
from che_lm.vocab import Vocab

REPO_ID = "HuggingFaceFW/fineweb-2"
DEFAULT_PARQUET = "data/cmn_Hani/train/000_00000.parquet"
DEFAULT_OUT_DIR = Path("data/annotated")
LOCAL_DEFAULT_OUT_DIR = Path("data/annotated_v2")

MIN_CHARS = 24
MAX_CHARS = 200  # g2pW 底层是 BERT(512)，切到 200 字内既防截断又能大幅提升 GPU Batch 吞吐
MIN_CJK = 4  # 短行（字幕台词等）最少汉字数；v1 的 HF 路径仍按 16 过滤
MIN_CJK_RATIO = 0.55  # 与 build_datasets_v3 的来源 profile 下限一致，不再二次收紧
SHARD_SIZE = 50_000
INFER_CHUNK = 256
BATCH_SIZE = 64  # g2pW 每个 BERT 前向的 query 数；库默认很小，GPU 利用率低

# 按句末标点切分超长段落，尽量保留完整语义给 g2pW 做多音字消歧
SENT_SPLIT_RE = re.compile(r"(?<=[。！？；\n])")
MULTI_SPACE_RE = re.compile(r"[ \t\u3000]+")


def quality_reason(
    text: str,
    valid_hanzi: set[str],
    min_cjk: int,
    min_cjk_ratio: float = 0.65,
    reading_less: frozenset[str] = frozenset(),
) -> str | None:
    """汉字数 / 汉字占比 / 词表覆盖三项过滤；返回 None 表示通过，否则返回淘汰原因。"""
    n = len(text)
    cjk_total = 0
    cjk_in_vocab = 0
    for ch in text:
        if ch in reading_less:
            return "no_reading_char"
        if is_cjk(ch):
            cjk_total += 1
            if ch in valid_hanzi:
                cjk_in_vocab += 1
    if cjk_total < min_cjk:
        return "cjk_lt_min"
    if cjk_total / n < min_cjk_ratio:
        return "cjk_ratio_lt_min"
    # 繁体字大多不在简体词表里，通过这一行自动剔除繁体文档
    if cjk_in_vocab / cjk_total < 0.96:
        return "vocab_coverage_lt_0.96"
    return None


def split_and_clean(doc: str, valid_hanzi: set[str]) -> list[str]:
    """HF 路径：把一篇原始文档切分成干净、24..200 字的简体中文语段"""
    chunks: list[str] = []
    for para in doc.splitlines():
        para = MULTI_SPACE_RE.sub(" ", para).strip()
        if len(para) < MIN_CHARS:
            continue

        # 按句子贪心拼接到 MAX_CHARS 以内
        buf = ""
        for sent in SENT_SPLIT_RE.split(para):
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > MAX_CHARS:
                if len(buf) >= MIN_CHARS:
                    chunks.append(buf)
                    buf = ""
                for i in range(0, len(sent), MAX_CHARS):
                    piece = sent[i : i + MAX_CHARS]
                    if len(piece) >= MIN_CHARS:
                        chunks.append(piece)
            elif len(buf) + len(sent) <= MAX_CHARS:
                buf += sent
            else:
                if len(buf) >= MIN_CHARS:
                    chunks.append(buf)
                buf = sent
        if len(buf) >= MIN_CHARS:
            chunks.append(buf)

    # 过滤繁体、外语、乱码与低汉字密度噪声
    return [text for text in chunks if quality_reason(text, valid_hanzi, 16) is None]


def annotate_texts(
    conv: G2PWConverter, texts: list[str], drop_stats: dict[str, int]
) -> tuple[list[int], list[str]]:
    """批量注音；返回 (保留行在 texts 中的下标, 对应的空格分隔归一化拼音)。
    注音长度与文本不一致的行计入 len_mismatch 并丢弃。"""
    kept_idx: list[int] = []
    kept_pinyins: list[str] = []
    for i, (sent, raw_pys) in enumerate(zip(texts, conv(texts), strict=True)):
        if len(raw_pys) != len(sent):
            drop_stats["len_mismatch"] = drop_stats.get("len_mismatch", 0) + 1
            continue
        kept_idx.append(i)
        kept_pinyins.append(
            " ".join(normalize_syl(ch, py) for ch, py in zip(sent, raw_pys, strict=True))
        )
    return kept_idx, kept_pinyins


def flush_shard(out_dir: Path, shard_idx: int, table: pa.Table) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_dir / f"shard_{shard_idx:04d}.parquet.tmp"
    final_path = out_dir / f"shard_{shard_idx:04d}.parquet"
    pq.write_table(table, tmp_path, compression="zstd")
    tmp_path.replace(final_path)
    return final_path


def parse_shard_spec(tokens: list[str] | None) -> set[int] | None:
    """把 `--shards 0-36 40 45-90` 解析成分片下标集合；未给则返回 None（全部）。"""
    if not tokens:
        return None
    picked: set[int] = set()
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            lo, hi = token.split("-", 1)
            lo_i, hi_i = int(lo), int(hi)
            if lo_i > hi_i:
                raise ValueError(f"分片范围写反了: {token}")
            picked.update(range(lo_i, hi_i + 1))
        else:
            picked.add(int(token))
    return picked


def run_smoke_test(conv: G2PWConverter) -> None:
    """开工前先验 3 句经典多音字 + 台普补丁，确认 GPU 与结果都正常"""
    cases = [
        "银行行长觉得这个方案很行。",
        "我和你一起把垃圾扔了。",
        "他长大了要去长沙出差。",
    ]
    outputs = conv(cases)
    print("\n--- g2pW 冒烟自检 ---")
    for sent, raw_pys in zip(cases, outputs, strict=True):
        pairs = [
            f"{ch}({normalize_syl(ch, py)})"
            for ch, py in zip(sent, raw_pys, strict=True)
            if is_cjk(ch)
        ]
        print(" ", " ".join(pairs))
    print("-" * 40)


def build_converter(
    force_cpu: bool = False, batch_size: int | None = None
) -> tuple[FastG2PWConverter, bool]:
    providers = ort.get_available_providers()
    use_cuda = not force_cpu and "CUDAExecutionProvider" in providers and torch.cuda.is_available()
    print(f"ONNX Runtime Providers: {providers}")
    print(
        f"g2pW 运行设备: {'CUDA (GPU)' if use_cuda else 'CPU (警告: 速度会很慢，请检查 onnxruntime-gpu)'}"
    )
    conv = FastG2PWConverter(
        style="pinyin",
        enable_non_tradional_chinese=True,
        use_cuda=use_cuda,
        batch_size=batch_size,
    )
    # 分词结果仍用 CachedWordTokenizer 包一层：Fast 路径自己会缓存，但极端输入走
    # G2PWConverter 兜底时（如 >510 token）同样能享受缓存；num_workers 已无意义。
    conv.tokenizer = CachedWordTokenizer(conv.tokenizer)
    conv.num_workers = 0
    return conv, use_cuda


def run_local(conv: FastG2PWConverter, vocab: Vocab, args: argparse.Namespace) -> None:
    """本地 parquet 入口：unify_corpus.py 的输出 -> 注音分片，一个输入分片对应一个输出分片。"""
    in_dir = Path(args.input_dir)
    out_dir = Path(args.output_dir) if args.output_dir else LOCAL_DEFAULT_OUT_DIR
    in_shards = sorted(in_dir.glob("shard_*.parquet"))
    if not in_shards:
        raise FileNotFoundError(f"{in_dir} 下没有 shard_*.parquet")
    if args.limit_shards > 0:
        in_shards = in_shards[: args.limit_shards]
    wanted = parse_shard_spec(args.shards)

    valid_hanzi = {tok for tok in vocab.id_to_token if len(tok) == 1 and is_cjk(tok)}
    reading_less = frozenset(vocab.reading_less_hanzi)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    state: dict = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    # 已完成 = state.json 记录的 + 输出目录里已经存在的分片（落盘是原子替换，存在即完整）。
    # 这样另一台机器跑完的分片直接拷进输出目录就算完成，不会被重算。
    done: set[str] = set(state.get("done", [])) | {p.stem for p in out_dir.glob("shard_*.parquet")}
    total_done = int(state.get("done_samples", 0))
    drop_stats: dict[str, int] = dict(state.get("drop_stats", {}))

    def save_state() -> None:
        tmp = state_path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(
                {
                    "done": sorted(done),
                    "done_samples": total_done,
                    "drop_stats": drop_stats,
                    "min_cjk": args.min_cjk,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        tmp.replace(state_path)

    todo = [
        (i, shard)
        for i, shard in enumerate(in_shards)
        if (wanted is None or i in wanted) and shard.stem not in done
    ]
    print(
        f"输入分片 {len(in_shards)} 个，本次处理 {len(todo)} 个"
        + (f"（已有 {len(done)} 个完成，跳过）" if done else "")
    )
    if not todo:
        print("没有需要处理的分片。")
        return
    for shard_idx, shard in todo:
        stem = shard.stem
        table = pq.read_table(shard)
        has_meta = "source" in table.column_names and "doc_id" in table.column_names
        texts = table.column("text").to_pylist()
        sources = table.column("source").to_pylist() if has_meta else ["unknown"] * len(texts)
        doc_ids = table.column("doc_id").to_pylist() if has_meta else [0] * len(texts)

        kept_texts: list[str] = []
        kept_sources: list[str] = []
        kept_docs: list[int] = []
        for text, source, doc_id in zip(texts, sources, doc_ids, strict=True):
            reason = quality_reason(
                text, valid_hanzi, args.min_cjk, args.min_cjk_ratio, reading_less
            )
            if reason is None:
                kept_texts.append(text)
                kept_sources.append(source)
                kept_docs.append(int(doc_id))
            else:
                drop_stats[reason] = drop_stats.get(reason, 0) + 1

        out_texts: list[str] = []
        out_pinyins: list[str] = []
        out_sources: list[str] = []
        out_docs: list[int] = []
        pbar = tqdm(total=len(kept_texts), desc=f"注音 {stem}", unit="行")
        for start in range(0, len(kept_texts), INFER_CHUNK):
            chunk = kept_texts[start : start + INFER_CHUNK]
            kept_idx, ann_pinyins = annotate_texts(conv, chunk, drop_stats)
            out_texts.extend(chunk[i] for i in kept_idx)
            out_pinyins.extend(ann_pinyins)
            out_sources.extend(kept_sources[start + i] for i in kept_idx)
            out_docs.extend(kept_docs[start + i] for i in kept_idx)
            pbar.update(len(chunk))
        pbar.close()

        saved = flush_shard(
            out_dir,
            shard_idx,
            pa.table(
                {
                    "text": pa.array(out_texts, pa.string()),
                    "pinyins": pa.array(out_pinyins, pa.string()),
                    "source": pa.array(out_sources, pa.string()),
                    "doc_id": pa.array(out_docs, pa.int64()),
                }
            ),
        )
        done.add(stem)
        total_done += len(out_texts)
        save_state()
        tqdm.write(f"[落盘] {saved} ({len(out_texts):,} 行，累计 {total_done:,})")

    print(f"\n本地注音完成：{total_done:,} 行，输出目录 {out_dir}")
    for k, v in sorted(drop_stats.items(), key=lambda kv: -kv[1]):
        print(f"  淘汰 [{k:<24}]: {v:,}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default=DEFAULT_PARQUET, help="HF 数据集内文件名")
    parser.add_argument("--target", type=int, default=500_000, help="目标注音语段数（HF 路径）")
    parser.add_argument(
        "--smoke-only", action="store_true", help="仅测试 g2pW 装没装好，不下载语料"
    )
    parser.add_argument(
        "--input-dir",
        default=None,
        help="本地 parquet 目录（unify_corpus.py 输出）；给定时不从 HF 拉取、不再切段",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help=f"输出目录；HF 路径默认 {DEFAULT_OUT_DIR}，本地路径默认 {LOCAL_DEFAULT_OUT_DIR}",
    )
    parser.add_argument("--min-cjk", type=int, default=MIN_CJK, help="本地路径：最少汉字数")
    parser.add_argument(
        "--min-cjk-ratio",
        type=float,
        default=MIN_CJK_RATIO,
        help="本地路径：汉字占比下限（v3 来源 profile 是 0.50–0.55）",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="g2pW 每次前向的 query 数，只影响速度不影响结果",
    )
    parser.add_argument(
        "--limit-shards", type=int, default=0, help="本地路径：最多处理 N 个输入分片（测速用）"
    )
    parser.add_argument(
        "--shards",
        nargs="*",
        default=None,
        metavar="SPEC",
        help="只处理这些输入分片，如 --shards 0-36 40 45-90；两台机器可分段并行，输出按分片下标合并",
    )
    parser.add_argument(
        "--cpu", action="store_true", help="强制 g2pW 用 CPU（慢，但不开独显；冒烟测试用）"
    )
    args = parser.parse_args()

    conv, _ = build_converter(force_cpu=args.cpu, batch_size=args.batch_size)
    run_smoke_test(conv)
    if args.smoke_only:
        return

    vocab = Vocab.load("data/vocab.json")
    if args.input_dir:
        run_local(conv, vocab, args)
        return

    out_dir = Path(args.output_dir) if args.output_dir else DEFAULT_OUT_DIR

    # 3. 断点续跑状态
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {"next_shard": 0, "done_samples": 0, "skip_docs": 0}

    if state["done_samples"] >= args.target:
        print(f"已有 {state['done_samples']:,} 条，已达到目标 {args.target:,}，无需重跑。")
        return

    valid_hanzi = {tok for tok in vocab.id_to_token if len(tok) == 1 and is_cjk(tok)}
    print(f"正在下载/定位 {REPO_ID}/{args.parquet} (约 4.84 GB，首次下载需要几分钟)...")
    local_parquet = hf_hub_download(
        repo_id=REPO_ID,
        filename=args.parquet,
        repo_type="dataset",
    )

    pf = pq.ParquetFile(local_parquet)
    seen_hashes: set[bytes] = set()
    pending_texts: list[str] = []
    shard_texts: list[str] = []
    shard_pinyins: list[str] = []

    next_shard = state["next_shard"]
    done_samples = state["done_samples"]
    skip_docs = state["skip_docs"]
    doc_idx = 0
    drop_stats: dict[str, int] = {}

    def save_state() -> None:
        state_path.write_text(
            json.dumps(
                {
                    "next_shard": next_shard,
                    "done_samples": done_samples,
                    "skip_docs": doc_idx,
                }
            ),
            encoding="utf-8",
        )

    def annotate_and_collect(batch_texts: list[str]) -> None:
        nonlocal done_samples, next_shard
        kept_idx, ann_pinyins = annotate_texts(conv, batch_texts, drop_stats)
        shard_texts.extend(batch_texts[i] for i in kept_idx)
        shard_pinyins.extend(ann_pinyins)
        done_samples += len(kept_idx)
        pbar.update(len(batch_texts))

        if len(shard_texts) >= SHARD_SIZE:
            saved = flush_shard(
                out_dir,
                next_shard,
                pa.table({"text": shard_texts, "pinyins": shard_pinyins}),
            )
            shard_texts.clear()
            shard_pinyins.clear()
            next_shard += 1
            save_state()
            tqdm.write(f"[落盘] {saved} (累计 {done_samples:,} 条)")

    pbar = tqdm(total=args.target, initial=done_samples, desc="g2pW 注音")
    for batch in pf.iter_batches(batch_size=512, columns=["text"]):
        for doc in batch.column("text").to_pylist():
            doc_idx += 1
            if doc_idx <= skip_docs or not doc:
                continue

            for seg in split_and_clean(doc, valid_hanzi):
                digest = hashlib.blake2b(seg.encode("utf-8"), digest_size=8).digest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                pending_texts.append(seg)

                if len(pending_texts) >= INFER_CHUNK:
                    annotate_and_collect(pending_texts)
                    pending_texts.clear()
                    if done_samples >= args.target:
                        break
            if done_samples >= args.target:
                break
        if done_samples >= args.target:
            break

    # 刷出尾巴
    if pending_texts and done_samples < args.target:
        need = args.target - done_samples
        annotate_and_collect(pending_texts[:need])
    if shard_texts:
        saved = flush_shard(
            out_dir, next_shard, pa.table({"text": shard_texts, "pinyins": shard_pinyins})
        )
        next_shard += 1
        save_state()
        tqdm.write(f"[落盘] {saved} (累计 {done_samples:,} 条)")

    pbar.close()
    print(f"全部完成！共注音 {done_samples:,} 条，输出目录: {out_dir}")


if __name__ == "__main__":
    main()
