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
OUT_DIR = Path("data/annotated")

MIN_CHARS = 24
MAX_CHARS = (
    200  # g2pW 底层是 BERT(512)，切到 200 字内既防截断又能大幅提升 GPU Batch 吞吐
)
SHARD_SIZE = 50_000
INFER_CHUNK = 256

# 按句末标点切分超长段落，尽量保留完整语义给 g2pW 做多音字消歧
SENT_SPLIT_RE = re.compile(r"(?<=[。！？；\n])")
MULTI_SPACE_RE = re.compile(r"[ \t\u3000]+")


def split_and_clean(doc: str, valid_hanzi: set[str]) -> list[str]:
    """把一篇原始文档切分成干净、24..200 字的简体中文语段"""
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
    cleaned: list[str] = []
    for text in chunks:
        n = len(text)
        cjk_total = 0
        cjk_in_vocab = 0
        for ch in text:
            if is_cjk(ch):
                cjk_total += 1
                if ch in valid_hanzi:
                    cjk_in_vocab += 1
        if cjk_total < 16:
            continue
        if cjk_total / n < 0.65:
            continue
        # 繁体字大多不在简体词表里，通过这一行自动剔除繁体文档
        if cjk_in_vocab / cjk_total < 0.96:
            continue
        cleaned.append(text)
    return cleaned


def flush_shard(shard_idx: int, texts: list[str], pinyins: list[str]) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = OUT_DIR / f"shard_{shard_idx:04d}.parquet.tmp"
    final_path = OUT_DIR / f"shard_{shard_idx:04d}.parquet"

    table = pa.table({"text": texts, "pinyins": pinyins})
    pq.write_table(table, tmp_path, compression="zstd")
    tmp_path.replace(final_path)
    return final_path


def run_smoke_test(conv: G2PWConverter) -> None:
    """开工前先验 3 句经典多音字 + 台普补丁，确认 GPU 与结果都正常"""
    cases = [
        "银行行长觉得这个方案很行。",
        "我和你一起把垃圾扔了。",
        "他长大了要去长沙出差。",
    ]
    outputs = conv(cases)
    print("\n--- g2pW 冒烟自检 ---")
    for sent, raw_pys in zip(cases, outputs):
        pairs = [
            f"{ch}({normalize_syl(ch, py)})"
            for ch, py in zip(sent, raw_pys)
            if is_cjk(ch)
        ]
        print(" ", " ".join(pairs))
    print("-" * 40)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", default=DEFAULT_PARQUET, help="HF 数据集内文件名")
    parser.add_argument("--target", type=int, default=500_000, help="目标注音语段数")
    parser.add_argument(
        "--smoke-only", action="store_true", help="仅测试 g2pW 装没装好，不下载语料"
    )
    args = parser.parse_args()

    # 1. 检查 CUDA / ONNX Runtime Provider
    providers = ort.get_available_providers()
    use_cuda = "CUDAExecutionProvider" in providers and torch.cuda.is_available()
    print(f"ONNX Runtime Providers: {providers}")
    print(
        f"g2pW 运行设备: {'CUDA (GPU)' if use_cuda else 'CPU (警告: 速度会很慢，请检查 onnxruntime-gpu)'}"
    )

    conv = FastG2PWConverter(
        style="pinyin",
        enable_non_tradional_chinese=True,
        use_cuda=use_cuda,
    )
    # 分词结果仍用 CachedWordTokenizer 包一层：Fast 路径自己会缓存，但极端输入走
    # G2PWConverter 兜底时（如 >510 token）同样能享受缓存；num_workers 已无意义。
    conv.tokenizer = CachedWordTokenizer(conv.tokenizer)
    conv.num_workers = 0
    run_smoke_test(conv)
    if args.smoke_only:
        return

    # 2. 加载简体汉字集合用于清洗过滤
    vocab = Vocab.load("data/vocab.json")
    valid_hanzi = {tok for tok in vocab.id_to_token if len(tok) == 1 and is_cjk(tok)}

    # 3. 断点续跑状态
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    state_path = OUT_DIR / "state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {"next_shard": 0, "done_samples": 0, "skip_docs": 0}

    if state["done_samples"] >= args.target:
        print(
            f"已有 {state['done_samples']:,} 条，已达到目标 {args.target:,}，无需重跑。"
        )
        return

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

    def annotate_and_collect(batch_texts: list[str]) -> None:
        nonlocal done_samples, next_shard
        raw_results = conv(batch_texts)
        for sent, raw_pys in zip(batch_texts, raw_results):
            if len(raw_pys) != len(sent):
                continue
            norm_pys = [normalize_syl(ch, py) for ch, py in zip(sent, raw_pys)]
            shard_texts.append(sent)
            shard_pinyins.append(" ".join(norm_pys))
            done_samples += 1
            pbar.update(1)

            if len(shard_texts) >= SHARD_SIZE:
                saved = flush_shard(next_shard, shard_texts, shard_pinyins)
                shard_texts.clear()
                shard_pinyins.clear()
                next_shard += 1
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
        saved = flush_shard(next_shard, shard_texts, shard_pinyins)
        next_shard += 1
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
        tqdm.write(f"[落盘] {saved} (累计 {done_samples:,} 条)")

    pbar.close()
    print(f"全部完成！共注音 {done_samples:,} 条，输出目录: {OUT_DIR}")


if __name__ == "__main__":
    main()
