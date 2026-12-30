"""g2pW 多音字标注器（数据预处理与评测共用）。

从 scripts/annotate_g2pw.py 抽出：FastG2PWConverter 绕过 g2pW 内部的
Dataset/DataLoader/torch 预处理，直接拼 numpy batch 喂 onnxruntime，
结果与原 G2PWConverter 一致；normalize_syl 把单字输出标准化为无调大陆拼音。
"""

from __future__ import annotations

import numpy as np
import onnxruntime as ort  # noqa: F401 - 确保模块级已加载，与 torch 的导入顺序由调用方控制
from g2pw import G2PWConverter
from pypinyin import Style, lazy_pinyin

from che_lm.vocab import is_hanzi

# 修正 g2pW 台湾口语读音 -> 大陆标准无调拼音
TAIWAN_TO_MAINLAND = {
    ("和", "han"): "he",
    ("垃", "le"): "la",
    ("圾", "se"): "ji",
    ("帧", "zheng"): "zhen",
    ("崖", "yai"): "ya",
    ("蜗", "gua"): "wo",
}


def is_cjk(ch: str) -> bool:
    """与 che_lm.vocab.is_hanzi 同口径：含扩展 A / 兼容 / 扩展 B–F 区汉字。"""
    return is_hanzi(ch)


def lower_preserving_length(text: str) -> str:
    """小写化且保证字符下标不变。

    Python 的 str.lower() 对极少数 Unicode 字符会改变长度（如 'İ' -> 'i̇'），
    会让 g2pW 按原句字符下标定位的 query 整体错位。正常文本直接走 str.lower()，
    只有长度变化时才逐字符兜底。
    """
    lowered = text.lower()
    if len(lowered) == len(text):
        return lowered
    chars: list[str] = []
    for ch in text:
        lo = ch.lower()
        chars.append(lo if len(lo) == 1 else ch)
    return "".join(chars)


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

    复用同一个 ONNX 模型和完全相同的前处理语义，但把 char_id、phoneme_mask 行
    预先算好，直接喂给 onnxruntime，结果与原实现一致。
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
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

            for bi, (_qi, ids, position_id, char_id) in enumerate(encoded):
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
            for (qi, _ids, _pos, _cid), pred in zip(encoded, preds.tolist(), strict=True):
                results[sent_ids[qi]][query_ids[qi]] = label_pinyins[pred]

        return results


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


def build_converter(
    model_dir: str = "G2PWModel/",
    use_cuda: bool | None = None,
    batch_size: int | None = None,
) -> FastG2PWConverter:
    """按项目既有配置构造标注器：pinyin 风格 + 繁转简 + 缓存分词器。

    Windows 下必须先 import torch 再创建 onnxruntime session，才能加载到
    CUDA ExecutionProvider；本模块顶层已 import onnxruntime，调用方需保证
    torch 更早导入（scripts 里沿用"先 import torch"的写法）。
    """
    if use_cuda is None:
        use_cuda = "CUDAExecutionProvider" in ort.get_available_providers()
    conv = FastG2PWConverter(
        model_dir=model_dir,
        style="pinyin",
        enable_non_tradional_chinese=True,
        use_cuda=use_cuda,
        batch_size=batch_size,
    )
    conv.tokenizer = CachedWordTokenizer(conv.tokenizer)
    conv.num_workers = 0
    return conv


def annotate_sentence(
    conv: FastG2PWConverter, sentence: str
) -> tuple[list[str], list[str]]:
    """对单句标注，返回 (汉字列表, 音节列表)；非汉字字符跳过。

    直接用于评测集：输出与 encode_dataset.py 的 pys 列同口径（空格分隔的无调拼音）。
    """
    raw = conv([sentence])[0]
    chars: list[str] = []
    syls: list[str] = []
    if len(raw) != len(sentence):
        return [], []
    for ch, py in zip(sentence, raw, strict=True):
        if is_cjk(ch):
            chars.append(ch)
            syls.append(normalize_syl(ch, py))
    return chars, syls
