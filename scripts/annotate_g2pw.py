import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# 先导入 torch，方便 Windows 下提前加载 CUDA 运行时环境（必须早于 onnxruntime）
import torch  # isort: skip
import onnxruntime as ort
from g2pw import G2PWConverter
from huggingface_hub import hf_hub_download
from pypinyin import Style, lazy_pinyin
from tqdm import tqdm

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


def lower_preserving_length(text: str) -> str:
    """小写化且保证字符下标不变。

    Python 的 str.lower() 对极少数 Unicode 字符会改变长度（如 'İ' -> 'i̇'），
    会让 g2pW 按原句字符下标定位的 query 整体错位，甚至查到多音字表之外的字。
    正常文本仍直接走 str.lower()，只有长度变化时才逐字符兜底。
    """
    lowered = text.lower()
    if len(lowered) == len(text):
        return lowered
    chars: list[str] = []
    for ch in text:
        lo = ch.lower()
        chars.append(lo if len(lo) == 1 else ch)
    return "".join(chars)

# 修正 g2pW 台湾口语读音 -> 大陆标准无调拼音
TAIWAN_TO_MAINLAND = {
    ("和", "han"): "he",
    ("垃", "le"): "la",
    ("圾", "se"): "ji",
    ("帧", "zheng"): "zhen",
    ("崖", "yai"): "ya",
    ("蜗", "gua"): "wo",
}


class CachedWordTokenizer:
    """按词缓存 tokenize 结果：g2pW 会把每句按多音字展开成 ~22 条查询并重复分词，
    transformers 的 tokenize 单次调用开销很大，缓存后 CPU 预处理耗时降约 3 倍。"""

    def __init__(self, tokenizer) -> None:
        self._tokenizer = tokenizer
        self._cache: dict[str, list[str]] = {}

    def tokenize(self, word: str) -> list[str]:
        tokens = self._cache.get(word)
        if tokens is None:
            tokens = self._tokenizer.tokenize(word)
            self._cache[word] = tokens
        return tokens

    def __getattr__(self, name: str):
        return getattr(self._tokenizer, name)


class FastG2PWConverter(G2PWConverter):
    """绕过 g2pW 内部的 Dataset/DataLoader/torch 预处理，直接拼 numpy batch。

    原实现每条多音字查询都要在 Python 里重新分词、构造 1305 维 phoneme mask、
    创建多个 torch.Tensor 再 collate，单进程预处理会占约 1/4 总耗时，导致 GPU
    在 batch 之间空等。这里复用同一个 ONNX 模型和完全相同的前处理语义，但把
    char_id、phoneme_mask 行预先算好，直接喂给 onnxruntime，结果与原实现一致。
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # 只有 window_size / use_char_phoneme 两个配置都满足时才启用快速路径
        use_char_phoneme = self.config.use_char_phoneme
        window_size = self.config.window_size
        if use_char_phoneme or window_size is None:
            self._fast_ok = False
            return
        self._fast_ok = True

        self._char_id = {ch: i for i, ch in enumerate(self.chars)}
        self._half_window = self.config.window_size // 2
        self._vocab = self.tokenizer.get_vocab()
        self._unk_id = self.tokenizer.unk_token_id
        self._cls_id = self.tokenizer.cls_token_id
        self._sep_id = self.tokenizer.sep_token_id
        self._token_cache: dict[
            str, tuple[tuple[int, ...], tuple[tuple[int, int], ...]]
        ] = {}

        n_labels = len(self.labels)
        masks = np.zeros((len(self.chars), n_labels), dtype=np.float32)
        if self.config.use_mask:
            for ch, phoneme_idxs in self.char2phonemes.items():
                masks[self._char_id[ch], phoneme_idxs] = 1.0
        else:
            masks[:] = 1.0
        self._phoneme_masks = masks
        if (
            getattr(self.style_convert_func, "__name__", "")
            == "_convert_bopomofo_to_pinyin"
        ):
            # 与原 _convert_bopomofo_to_pinyin 结果一致，只是提前转换时不要打印
            # 那 8 个缺字典项的罕见音节的 warning。
            label_pinyins: list[str | None] = []
            for label in self.labels:
                component = self.bopomofo_convert_dict.get(label[:-1])
                label_pinyins.append(component + label[-1] if component else None)
            self._label_pinyins = label_pinyins
        else:
            self._label_pinyins = [
                self.style_convert_func(label) for label in self.labels
            ]

    def _tokenize_cached(
        self, word: str
    ) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...]]:
        """返回 (token_id 序列, 各 token 相对 word 的字符区间)，语义同 g2pw tokenize_and_map。"""
        entry = self._token_cache.get(word)
        if entry is not None:
            return entry

        word_tokens = self.tokenizer.tokenize(word)
        if len(word_tokens) == 0 or word_tokens == ["[UNK]"]:
            entry = ((self._unk_id,), ((0, len(word)),))
        else:
            ids: list[int] = []
            spans: list[tuple[int, int]] = []
            cur = 0
            vocab = self._vocab
            unk_id = self._unk_id
            for token in word_tokens:
                cleaned = token.removeprefix("##")
                ids.append(vocab.get(token, unk_id))
                token_len = len(cleaned)
                spans.append((cur, cur + token_len))
                cur += token_len
            entry = (tuple(ids), tuple(spans))
        self._token_cache[word] = entry
        return entry

    def _encode_query(self, text: str, query_id: int) -> tuple[list[int], int | None]:
        """把截断后的窗口编码成 token id 列表和 query 字对应的 token 位置(+1 for CLS)。"""
        n = len(text)
        ids: list[int] = []
        query_token_pos = -1
        i = 0
        token_cache = self._token_cache
        while i < n:
            ch = text[i]
            if ch == " ":
                i += 1
                while i < n and text[i] == " ":
                    i += 1
                continue

            if "a" <= ch <= "z" or "A" <= ch <= "Z" or "0" <= ch <= "9":
                j = i + 1
                while j < n:
                    cj = text[j]
                    if "a" <= cj <= "z" or "A" <= cj <= "Z" or "0" <= cj <= "9":
                        j += 1
                    else:
                        break
                word = text[i:j]
            else:
                word = ch
                j = i + 1

            entry = token_cache.get(word)
            if entry is None:
                entry = self._tokenize_cached(word)
            word_ids, spans = entry

            if i <= query_id < j:
                rel_q = query_id - i
                base = len(ids)
                for k, (s, e) in enumerate(spans):
                    if s <= rel_q < e:
                        query_token_pos = base + k
                        break
            ids.extend(word_ids)
            i = j

        if query_token_pos < 0:
            return ids, None
        return ids, query_token_pos + 1

    def __call__(self, sentences):
        if not getattr(self, "_fast_ok", False):
            return super().__call__(sentences)

        raw_sentences = sentences
        if isinstance(sentences, str):
            sentences = [sentences]

        if self.enable_non_tradional_chinese:
            translated_sentences = []
            for sent in sentences:
                translated_sent = self._convert_s2t(sent)
                assert len(translated_sent) == len(sent)
                translated_sentences.append(translated_sent)
            sentences = translated_sentences

        texts, query_ids, sent_ids, results = self._prepare_data(sentences)
        if len(texts) == 0:
            return results

        bs = self.batch_size
        half = self._half_window
        masks = self._phoneme_masks
        char_id_map = self._char_id
        label_pinyins = self._label_pinyins
        cls_id = self._cls_id
        sep_id = self._sep_id
        session = self.session_g2pw
        n_queries = len(texts)

        for b0 in range(0, n_queries, bs):
            b1 = min(b0 + bs, n_queries)
            encoded: list[tuple[int, list[int], int, int]] = []
            max_tokens = 0

            for qi in range(b0, b1):
                text = texts[qi]
                q = query_ids[qi]
                start = max(0, q - half)
                end = min(len(text), q + half)
                window = lower_preserving_length(text[start:end])
                rel_q = q - start
                ids, position_id = self._encode_query(window, rel_q)
                if len(ids) > 510:
                    # 极端长/异常分词走原实现兜底，保证 512 截断等行为完全一致
                    return super().__call__(raw_sentences)
                char_id = (
                    char_id_map.get(window[rel_q]) if position_id is not None else None
                )
                if position_id is None or char_id is None:
                    # 单个异常 query 不阻塞整批：结果保持 None，
                    # 下游 normalize_syl 会用 pypinyin 兜底。
                    continue
                encoded.append((qi, ids, position_id, char_id))
                max_tokens = max(max_tokens, len(ids))

            if not encoded:
                continue

            batch_n = len(encoded)
            seq_len = max_tokens + 2
            input_ids = np.zeros((batch_n, seq_len), dtype=np.int64)
            attention_mask = np.zeros((batch_n, seq_len), dtype=np.int64)
            char_ids = np.empty(batch_n, dtype=np.int64)
            position_ids = np.empty(batch_n, dtype=np.int64)

            for bi, (qi, ids, position_id, char_id) in enumerate(encoded):
                valid_len = len(ids) + 2
                input_ids[bi, 0] = cls_id
                input_ids[bi, 1 : valid_len - 1] = ids
                input_ids[bi, valid_len - 1] = sep_id
                attention_mask[bi, :valid_len] = 1
                position_ids[bi] = position_id
                char_ids[bi] = char_id

            token_type_ids = np.zeros((batch_n, seq_len), dtype=np.int64)
            probs = session.run(
                None,
                {
                    "input_ids": input_ids,
                    "token_type_ids": token_type_ids,
                    "attention_mask": attention_mask,
                    "phoneme_mask": masks[char_ids],
                    "char_ids": char_ids,
                    "position_ids": position_ids,
                },
            )[0]
            assert isinstance(probs, np.ndarray)
            preds = probs.argmax(axis=-1)
            for bi, pred in enumerate(preds.tolist()):
                qi = encoded[bi][0]
                results[sent_ids[qi]][query_ids[qi]] = label_pinyins[pred]

        return results


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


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


def normalize_syl(ch: str, raw_py: str | None) -> str:
    """将 g2pW 单字输出标准化为无调大陆拼音；非汉字返回 '-'"""
    if not is_cjk(ch):
        return "-"

    if not raw_py:
        fallback = lazy_pinyin(ch, style=Style.NORMAL, errors="ignore")
        raw_py = fallback[0] if fallback else ""

    s = raw_py.strip().lower().rstrip("012345")
    s = s.replace("u:", "v").replace("ü", "v")
    s = TAIWAN_TO_MAINLAND.get((ch, s), s)

    if s.isascii() and s.isalpha() and any(v in s for v in "aoeiuv"):
        return s
    return "-"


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
