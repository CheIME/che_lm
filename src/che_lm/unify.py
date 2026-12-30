"""语料统一规则（clean_v2 + clean_v3 -> v2 训练格式）。

规则见 reports/v2_data_plan.md §3.1：
- 短行（< min_chars）：汉字数 < min_cjk 丢弃，其余原样保留（字幕台词、论坛短回复的边界本身
  完整，打包时由 PAD 对齐，不切不合）。
- 长行（> max_chars）：按句末标点切句、贪心拼到 <= max_chars；单句仍超长再按逗号类切；
  仍超长硬切；尾部 < min_chars 并入上一段（结果 <= tail_max），否则丢弃。
- 其余直通。
- 去重：归一化哈希（去掉非汉字/字母/数字并小写）全局跨源、先到先得。
- doc_id：原始行归一化哈希（int64），长行切出的所有段共享，供编码阶段做文档级切分。
"""

import hashlib
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from che_lm.vocab import HANZI_CLASS

MIN_CHARS = 24
MAX_CHARS = 200
TAIL_MAX = 240
MIN_CJK = 4

# 句末标点：中文句末/分号/换行，以及后接空白或行尾的半角 . ? !
SENT_SPLIT_RE = re.compile(r"(?<=[。！？；\n])|(?<=[.?!])(?=\s|$)")
# 单句超长时的二级切分：逗号类
CLAUSE_SPLIT_RE = re.compile(r"(?<=[，、,；：;])")
CJK_RE = re.compile(f"[{HANZI_CLASS}]")
NORM_STRIP_RE = re.compile(f"[^{HANZI_CLASS}A-Za-z0-9]")
COMPAT_RE = re.compile(r"[\uf900-\ufaff]")
SENTENCE_FINAL = frozenset('。！？；…”"』」）)?!.')

LEN_BUCKETS: tuple[tuple[int, int], ...] = (
    (0, 7),
    (8, 15),
    (16, 23),
    (24, 49),
    (50, 99),
    (100, 199),
    (200, 1 << 30),
)


def count_cjk(text: str) -> int:
    return len(CJK_RE.findall(text))


def normalize_compat_ideographs(text: str) -> str:
    """兼容区汉字（U+F900–FAFF）是同一字的兼容码位，统一成规范码位（不→不、年→年）。

    规范字表里有 7 个字只以兼容码位出现，pypinyin / g2pW 都查不到读音；语料里出现时
    直接换成规范字，1:1 等长替换，不影响后续按字对齐的注音。"""
    if not COMPAT_RE.search(text):
        return text
    return "".join(
        unicodedata.normalize("NFKC", ch) if "\uf900" <= ch <= "\ufaff" else ch for ch in text
    )


def norm_key(text: str) -> str:
    return NORM_STRIP_RE.sub("", text).lower()


def norm_hash(text: str) -> int:
    key = norm_key(text).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")


def doc_id_of(text: str) -> int:
    """原始行归一化哈希，落在 int64 范围内，可直接存 parquet int64 列。"""
    key = norm_key(text).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big", signed=True)


def ends_with_sentence_punct(text: str) -> bool:
    return bool(text) and text[-1] in SENTENCE_FINAL


def len_bucket(n: int) -> int:
    for i, (lo, hi) in enumerate(LEN_BUCKETS):
        if lo <= n <= hi:
            return i
    return len(LEN_BUCKETS) - 1


def split_long(
    text: str,
    max_chars: int = MAX_CHARS,
    min_chars: int = MIN_CHARS,
    tail_max: int = TAIL_MAX,
) -> list[str]:
    """把超长行按句末标点贪心拼成 <= max_chars 的段；返回可能为空。"""
    out: list[str] = []
    buf = ""
    for sent in SENT_SPLIT_RE.split(text):
        sent = sent.strip()
        if not sent:
            continue
        if len(sent) > max_chars:
            if len(buf) >= min_chars:
                out.append(buf)
            else:
                sent = buf + sent  # 短头单独成段不够长，并进超长句一起切，保持顺序
            buf = ""
            sub_buf = ""
            for clause in CLAUSE_SPLIT_RE.split(sent):
                clause = clause.strip()
                if not clause:
                    continue
                while len(clause) > max_chars:
                    if sub_buf:
                        out.append(sub_buf)
                        sub_buf = ""
                    out.append(clause[:max_chars])
                    clause = clause[max_chars:]
                if sub_buf and len(sub_buf) + len(clause) > max_chars:
                    out.append(sub_buf)
                    sub_buf = clause
                else:
                    sub_buf += clause
            if sub_buf:
                if len(sub_buf) >= min_chars:
                    out.append(sub_buf)
                elif out and len(out[-1]) + len(sub_buf) <= tail_max:
                    out[-1] += sub_buf
            continue
        if len(buf) + len(sent) <= max_chars:
            buf += sent
        else:
            if len(buf) >= min_chars:
                out.append(buf)
                buf = sent
            else:
                buf += sent
    if len(buf) >= min_chars:
        out.append(buf)
    elif out and len(out[-1]) + len(buf) <= tail_max:
        out[-1] += buf
    return out


@dataclass
class SourceStats:
    in_rows: int = 0
    in_chars: int = 0
    out_rows: int = 0
    out_chars: int = 0
    short_kept: int = 0
    short_drop: int = 0
    short_drop_chars: int = 0
    long_rows: int = 0
    dup: int = 0
    dup_chars: int = 0
    final_punct: int = 0
    len_hist: list[int] = field(default_factory=lambda: [0] * len(LEN_BUCKETS))


@dataclass
class UnifyStats:
    sources: dict[str, SourceStats] = field(default_factory=dict)
    cross_dup: Counter[tuple[str, str]] = field(default_factory=Counter)

    def src(self, name: str) -> SourceStats:
        return self.sources.setdefault(name, SourceStats())

    @property
    def in_rows(self) -> int:
        return sum(s.in_rows for s in self.sources.values())

    @property
    def in_chars(self) -> int:
        return sum(s.in_chars for s in self.sources.values())

    @property
    def out_rows(self) -> int:
        return sum(s.out_rows for s in self.sources.values())

    @property
    def out_chars(self) -> int:
        return sum(s.out_chars for s in self.sources.values())

    def to_dict(self) -> dict[str, object]:
        return {
            "totals": {
                "in_rows": self.in_rows,
                "in_chars": self.in_chars,
                "out_rows": self.out_rows,
                "out_chars": self.out_chars,
            },
            "sources": {
                name: {
                    **{k: v for k, v in vars(s).items() if k != "len_hist"},
                    "len_hist": s.len_hist,
                }
                for name, s in sorted(self.sources.items())
            },
            "cross_source_dup": [
                {"a": a, "b": b, "rows": n} for (a, b), n in self.cross_dup.most_common(20)
            ],
        }


class Unifier:
    """逐行应用统一规则；跨行状态只有去重表与统计。"""

    def __init__(
        self,
        min_chars: int = MIN_CHARS,
        max_chars: int = MAX_CHARS,
        tail_max: int = TAIL_MAX,
        min_cjk: int = MIN_CJK,
    ) -> None:
        self.min_chars = min_chars
        self.max_chars = max_chars
        self.tail_max = tail_max
        self.min_cjk = min_cjk
        self.stats = UnifyStats()
        self._seen: dict[int, str] = {}  # 段级归一化哈希 -> 首次出现的来源

    def process(self, text: str, source: str) -> list[tuple[str, int]]:
        """返回保留的 (段文本, doc_id)；同一原始行切出的段共享 doc_id。"""
        text = normalize_compat_ideographs(text)
        st = self.stats.src(source)
        n = len(text)
        st.in_rows += 1
        st.in_chars += n

        if n < self.min_chars:
            if count_cjk(text) < self.min_cjk:
                st.short_drop += 1
                st.short_drop_chars += n
                return []
            pieces = [text]
        elif n <= self.max_chars:
            pieces = [text]
        else:
            st.long_rows += 1
            pieces = split_long(text, self.max_chars, self.min_chars, self.tail_max)

        doc_id = doc_id_of(text)
        kept: list[tuple[str, int]] = []
        for piece in pieces:
            piece = piece.strip()
            if not piece or count_cjk(piece) < self.min_cjk:
                continue
            key = norm_hash(piece)
            first = self._seen.get(key)
            if first is not None:
                st.dup += 1
                st.dup_chars += len(piece)
                if first != source:
                    self.stats.cross_dup[tuple(sorted((first, source)))] += 1
                continue
            self._seen[key] = source
            st.out_rows += 1
            st.out_chars += len(piece)
            if len(piece) < self.min_chars:
                st.short_kept += 1
            if ends_with_sentence_punct(piece):
                st.final_punct += 1
            st.len_hist[len_bucket(len(piece))] += 1
            kept.append((piece, doc_id))
        return kept
