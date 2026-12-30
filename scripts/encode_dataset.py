from __future__ import annotations

import argparse
import logging
import os
import re
import warnings
from array import array
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

with warnings.catch_warnings():
    # jieba 0.42.1 导入时会触发 pkg_resources 弃用警告；默认 16 个 worker 会重复 16 遍
    warnings.filterwarnings("ignore", message="pkg_resources is deprecated.*", category=UserWarning)
import jieba
import numpy as np
import pyarrow.parquet as pq
from opencc import OpenCC
from tqdm import tqdm

# torch 仅主进程落盘时使用：移到 save_split 内延迟导入，避免 Windows spawn 的
# 每个 worker 都加载 torch，白白占用大量内存导致并行时 MemoryError。
from che_lm.config import CheLMConfig
from che_lm.unify import doc_id_of
from che_lm.vocab import HANZI_CLASS, Vocab

DEFAULT_INPUT_DIR = Path("data/annotated")
VOCAB_PATH = Path("data/vocab.json")
DEFAULT_TRAIN_OUT = Path("data/train.pt")
DEFAULT_VAL_OUT = Path("data/val.pt")
CHUNK_ROWS = 10_000
DEFAULT_WORKERS = min(16, os.cpu_count() or 1)
UNKNOWN_SOURCE = "unknown"

# 位置边界位标志（存进 uint8 flags）
FLAG_WORD_START = 1 << 0  # 词首（允许作为拼音输入起点）
FLAG_WORD_END = 1 << 1  # 词尾（允许作为完整词输入终点）
FLAG_CLAUSE_START = 1 << 2  # 段首或分句标点之后（允许作为 zero_ctx 冷启动起点）

# 连续汉字（含扩展 A / 兼容 / 扩展 B–F）| 连续英文 | 连续数字 | 单个其他字符
TOKEN_RE = re.compile(f"[{HANZI_CLASS}]+|[A-Za-z]+|[0-9]+|.")
CJK_CHAR_RE = re.compile(f"[{HANZI_CLASS}]")

# 触发新分句边界的标点
CLAUSE_PUNCT = set("，。！？；：,!?;\n“”‘’\"'（）()【】《》—…")
# 句读计数用：短行（"好的。"）标点占比天然偏高，占比阈值只对较长的行生效
NORMAL_PUNCT = set("，。！？；：、,.")
PUNCT_RATIO_MIN_LEN = 12

# 常见 SEO / 博彩 / 采集站黑词（均在繁转简之后匹配）
SPAM_KEYWORDS = (
    "赌球",
    "足彩",
    "博彩",
    "时时彩",
    "六合彩",
    "威尼斯人",
    "澳门赌场",
    "娱乐城",
    "开奖结果",
    "代理加盟",
    "代开发票",
    "办证",
    "成人视频",
    "无码",
    "色情",
    "激情小说",
    "在线观看",
    "百度云下载",
    "迅雷下载",
    "全集免费",
    "竞猜",
    "微信号",
    "加微信",
    "QQ群",
    "淘宝客",
    "返利网",
)

# 明显港台高频用词/异体字（即使繁简同形也尽量过滤，保持大陆口语风格纯净）
TW_MARKERS = (
    "唬烂",
    "部落格",
    "软体",
    "网路",
    "资讯",
    "影片",
    "萤幕",
    "伺服器",
    "滑鼠",
    "计程车",
    "捷运",
    "印表机",
    "随身碟",
    "记忆体",
    "作业系统",
    "怎麽",
    "什麽",
)

# t2s 不会转换“著”，需按读音区分：著(zhe/zhao/zhuo) -> 着，著(zhu) 保留（著名、著作）
ZHE_READINGS = frozenset({"zhe", "zhao", "zhuo"})

BAD_SEP_RE = re.compile(r"[-|_/]{1}")
REPEAT_CHAR_RE = re.compile(r"([^\s])\1{5,}")

MAX_UNK_RATIO = 0.015
MAX_INVALID_SYLLABLE_RATIO = 0.02
MAX_FRAGMENTATION = 0.60


@dataclass
class EncodeContext:
    cfg: CheLMConfig
    vocab: Vocab
    cc: OpenCC
    homophone_sets: dict[int, set[int]]
    char_id_table: list[int]
    min_cjk: int = 4
    source_to_id: dict[str, int] | None = None
    reading_less: frozenset[str] = frozenset()


@dataclass
class ChunkResult:
    chars: array
    syls: array
    flags: array
    offsets: array
    sources: array  # uint8, 每个保留行一个来源 id
    docs: array  # int64, 每个保留行一个文档哈希
    total_raw: int
    drop_stats: Counter[str]
    conv_stats: Counter[str]


@dataclass
class EncodedDataset:
    chars: array
    syls: array
    flags: array
    offsets: array
    sources: array
    docs: array
    total_raw: int
    kept: int
    drop_stats: Counter[str]
    conv_stats: Counter[str]
    source_names: list[str]


def check_text_quality(text: str, pys: list[str], min_cjk: int = 4) -> str | None:
    """在简体文本上质检；返回 None 表示通过，否则返回淘汰原因。

    短行（字幕台词、论坛短回复）是合法输入：只要汉字数 >= min_cjk 就不按总长度淘汰，
    标点占比阈值也只对 PUNCT_RATIO_MIN_LEN 以上的行生效。"""
    n = len(text)
    if len(CJK_CHAR_RE.findall(text)) < min_cjk:
        return "too_short"

    # 1. 黑词与明显港台词
    for kw in SPAM_KEYWORDS:
        if kw in text:
            return "spam_keyword"
    for kw in TW_MARKERS:
        if kw in text:
            return "tw_marker"

    # 兜底：正常流程下 著(zhe) 已转成 着、麽 已转成 么，这里拦住异常残留
    for ch, py in zip(text, pys, strict=True):
        if ch == "著" and py in ZHE_READINGS:
            return "tw_zhe"
        if ch == "麽":
            return "tw_mo"

    # 2. 异常符号堆砌与字符刷屏
    if len(BAD_SEP_RE.findall(text)) >= 4:
        return "seo_sep"
    if REPEAT_CHAR_RE.search(text):
        return "repeat_spam"

    # 3. 长段落缺少正常句读（常见于导航栏/SEO 关键词堆砌）；换行也算句读
    punct_cnt = sum(1 for ch in text if ch in NORMAL_PUNCT or ch == "\n")
    if n >= 55 and punct_cnt == 0:
        return "no_punct_long"
    if n >= PUNCT_RATIO_MIN_LEN and punct_cnt / n > 0.25:
        return "too_much_punct"

    return None


def simplify_text(text: str, pys: list[str], cc: OpenCC) -> tuple[str | None, int]:
    """先按读音把“著”转成“着”，再整体做 OpenCC t2s 繁转简。

    先转“著->着”是为了让 t2s 的词语规则也能生效（例如“藉著”先变“藉着”，
    再被 t2s 转成“借着”）。返回 (简体文本, 著->着 次数)；长度变化返回 (None, 0)。
    """
    pre_chars: list[str] = []
    zhe_converted = 0
    for ch, py in zip(text, pys, strict=True):
        if ch == "著" and py in ZHE_READINGS:
            pre_chars.append("着")
            zhe_converted += 1
        else:
            pre_chars.append(ch)

    simplified = cc.convert("".join(pre_chars))
    if len(simplified) != len(text):
        return None, 0
    return simplified, zhe_converted


def encode_pair(
    text: str,
    pinyins_str: str,
    ctx: EncodeContext,
    drop_stats: Counter[str],
    conv_stats: Counter[str],
) -> tuple[list[int], list[int], list[int]] | None:
    pys = pinyins_str.split(" ")
    if len(pys) != len(text):
        drop_stats["len_mismatch"] += 1
        return None

    simplified, zhe_converted = simplify_text(text, pys, ctx.cc)
    if simplified is None:
        drop_stats["convert_len_diff"] += 1
        return None

    reason = check_text_quality(simplified, pys, ctx.min_cjk)
    if reason is not None:
        drop_stats[reason] += 1
        return None
    # 没有任何读音的汉字（兼容区异体字）不能被预测，含它们的语段整体丢弃
    if ctx.reading_less and any(ch in ctx.reading_less for ch in simplified):
        drop_stats["no_reading_char"] += 1
        return None

    changed_positions: set[int] = set()
    if simplified != text:
        changed_positions = {
            i
            for i, (before, after) in enumerate(zip(text, simplified, strict=True))
            if before != after
        }
    converted_chars = len(changed_positions)

    cfg = ctx.cfg
    unk_id = cfg.unk_id
    eng_id = cfg.eng_id
    num_id = cfg.num_id
    char_id_table = ctx.char_id_table
    token_to_id = ctx.vocab.token_to_id
    homophone_sets = ctx.homophone_sets
    token_finditer = TOKEN_RE.finditer
    lcut = jieba.lcut

    char_ids: list[int] = []
    syl_ids: list[int] = []
    flags: list[int] = []

    unk_cnt = 0
    cjk_total = 0
    invalid_syl_cnt = 0
    single_word_chars = 0
    prev_is_clause_boundary = True  # 段首天然是分句起点

    for match in token_finditer(simplified):
        seg = match.group(0)
        start = match.start()
        ch0 = seg[0]

        if CJK_CHAR_RE.match(ch0):
            # 对连续汉字段做精确分词，同时产出词边界与乱码碎片率统计
            words = lcut(seg, HMM=True)
            offset = 0
            for w in words:
                w_len = len(w)
                cjk_total += w_len
                if w_len == 1:
                    single_word_chars += 1

                for k, ch in enumerate(w):
                    pos = start + offset + k
                    # 查表只覆盖 BMP；扩展 B–F 区汉字走词表 dict
                    cid = (
                        char_id_table[ord(ch)]
                        if ord(ch) < len(char_id_table)
                        else token_to_id.get(ch, unk_id)
                    )
                    sid = token_to_id.get(pys[pos], 0)
                    homophones = homophone_sets.get(sid)
                    valid_syl = cid != unk_id and homophones is not None and cid in homophones

                    is_converted_pos = bool(changed_positions) and pos in changed_positions
                    if cid == unk_id:
                        unk_cnt += 1
                        if is_converted_pos:
                            drop_stats["convert_pinyin_mismatch"] += 1
                            return None
                        sid = 0
                    elif not valid_syl:
                        if is_converted_pos:
                            drop_stats["convert_pinyin_mismatch"] += 1
                            return None
                        invalid_syl_cnt += 1
                        sid = 0

                    f = 0
                    if k == 0:
                        f |= FLAG_WORD_START
                    if k == w_len - 1:
                        f |= FLAG_WORD_END
                    if offset == 0 and k == 0 and prev_is_clause_boundary:
                        f |= FLAG_CLAUSE_START

                    char_ids.append(cid)
                    syl_ids.append(sid)
                    flags.append(f)

                offset += w_len
            prev_is_clause_boundary = False

        elif ch0.isascii() and ch0.isalpha():
            char_ids.append(eng_id)
            syl_ids.append(0)
            flags.append(0)
            prev_is_clause_boundary = False

        elif ch0.isdigit():
            char_ids.append(num_id)
            syl_ids.append(0)
            flags.append(0)
            prev_is_clause_boundary = False

        elif seg.isspace():
            continue

        else:
            code = ord(seg)
            cid = char_id_table[code] if code < len(char_id_table) else token_to_id.get(seg, unk_id)
            if cid == unk_id:
                unk_cnt += 1
            char_ids.append(cid)
            syl_ids.append(0)
            flags.append(0)
            prev_is_clause_boundary = seg in CLAUSE_PUNCT

    total_len = len(char_ids)
    # 短行只要求汉字数达标（字幕台词 4 个汉字也是合法样本），不再要求总长 >= 20
    if total_len == 0 or cjk_total < ctx.min_cjk:
        drop_stats["short_after_encode"] += 1
        return None

    # 严控 [UNK] 比例，避免上文充满占位符
    if unk_cnt / total_len > MAX_UNK_RATIO:
        drop_stats["high_unk"] += 1
        return None

    # 注音与汉字不匹配比例过高（多为转换后读音对不上或注音噪声）
    if cjk_total > 0 and invalid_syl_cnt / cjk_total > MAX_INVALID_SYLLABLE_RATIO:
        drop_stats["invalid_syllable"] += 1
        return None

    # 乱码/生僻古文/随机词堆拦截：单字词占比过高直接淘汰（短行不适用）
    if cjk_total >= 20 and single_word_chars / cjk_total > MAX_FRAGMENTATION:
        drop_stats["high_fragmentation"] += 1
        return None

    if converted_chars:
        conv_stats["converted_samples"] += 1
        conv_stats["converted_chars"] += converted_chars
        conv_stats["converted_zhe"] += zhe_converted

    return char_ids, syl_ids, flags


def _build_char_id_table(vocab: Vocab, unk_id: int) -> list[int]:
    """预建 BMP 单字符 -> token id 查表，热路径避免 dict 查找与 encode 调用。"""
    table = [unk_id] * 0x10000
    for token, token_id in vocab.token_to_id.items():
        if len(token) == 1:
            code = ord(token)
            if code < len(table):
                table[code] = token_id
    return table


def build_context(
    vocab_path: str | Path = VOCAB_PATH,
    min_cjk: int = 4,
    source_names: list[str] | None = None,
) -> EncodeContext:
    jieba.setLogLevel(logging.WARNING)
    jieba.initialize()

    cfg = CheLMConfig()
    vocab = Vocab.load(vocab_path)
    assert len(vocab) < 32768, "词表超过 int16 上限"
    names = [UNKNOWN_SOURCE] + [s for s in (source_names or []) if s != UNKNOWN_SOURCE]
    assert len(names) <= 256, "来源数超过 uint8 上限"
    return EncodeContext(
        cfg=cfg,
        vocab=vocab,
        cc=OpenCC("t2s"),
        homophone_sets={sid: set(cids) for sid, cids in vocab.syl_to_char_ids.items()},
        char_id_table=_build_char_id_table(vocab, cfg.unk_id),
        min_cjk=min_cjk,
        source_to_id={name: i for i, name in enumerate(names)},
        reading_less=frozenset(vocab.reading_less_hanzi),
    )


def collect_source_names(shards: list[Path]) -> list[str]:
    """扫描输入分片的 source 列（没有该列时返回空），按名字排序保证 id 稳定。"""
    names: set[str] = set()
    for shard in shards:
        pf = pq.ParquetFile(shard)
        if "source" not in pf.schema_arrow.names:
            continue
        col = pq.read_table(shard, columns=["source"]).column("source")
        names.update(col.unique().to_pylist())
    return sorted(names)


def encode_chunk(task: tuple[str, int, int], ctx: EncodeContext) -> ChunkResult:
    shard_path, start, stop = task
    pf = pq.ParquetFile(shard_path)
    columns = ["text", "pinyins"] + [c for c in ("source", "doc_id") if c in pf.schema_arrow.names]
    table = pq.read_table(shard_path, columns=columns)
    row_count = table.num_rows
    stop = min(stop, row_count)
    if start > 0 or stop < row_count:
        table = table.slice(start, max(0, stop - start))

    texts = table.column("text").to_pylist()
    pinyins = table.column("pinyins").to_pylist()
    has_source = "source" in table.column_names
    sources = table.column("source").to_pylist() if has_source else [UNKNOWN_SOURCE] * len(texts)
    has_doc = "doc_id" in table.column_names
    docs = table.column("doc_id").to_pylist() if has_doc else [0] * len(texts)

    chars = array("h")
    syls = array("h")
    flags = array("B")
    offsets = array("q", [0])
    out_sources = array("B")
    out_docs = array("q")
    drop_stats: Counter[str] = Counter()
    conv_stats: Counter[str] = Counter()
    total_raw = 0
    source_to_id = ctx.source_to_id or {UNKNOWN_SOURCE: 0}

    for text, pinyins_str, source, doc_id in zip(texts, pinyins, sources, docs, strict=True):
        total_raw += 1
        item = encode_pair(text, pinyins_str, ctx, drop_stats, conv_stats)
        if item is None:
            continue
        char_ids, syl_ids, item_flags = item
        chars.extend(char_ids)
        syls.extend(syl_ids)
        flags.extend(item_flags)
        offsets.append(len(chars))
        out_sources.append(source_to_id.get(source, 0))
        out_docs.append(int(doc_id) if has_doc else doc_id_of(text))

    return ChunkResult(
        chars=chars,
        syls=syls,
        flags=flags,
        offsets=offsets,
        sources=out_sources,
        docs=out_docs,
        total_raw=total_raw,
        drop_stats=drop_stats,
        conv_stats=conv_stats,
    )


_WORKER_CTX: EncodeContext | None = None


def _init_worker(vocab_path: str, min_cjk: int, source_names: list[str]) -> None:
    global _WORKER_CTX
    _WORKER_CTX = build_context(vocab_path, min_cjk, source_names)


def _process_chunk(task: tuple[str, int, int]) -> ChunkResult:
    assert _WORKER_CTX is not None, "worker 未初始化"
    return encode_chunk(task, _WORKER_CTX)


def build_tasks(shards: list[Path]) -> tuple[list[tuple[str, int, int]], int]:
    tasks: list[tuple[str, int, int]] = []
    total_rows = 0
    for shard in shards:
        row_count = pq.ParquetFile(shard).metadata.num_rows
        total_rows += row_count
        for start in range(0, row_count, CHUNK_ROWS):
            tasks.append((str(shard), start, min(start + CHUNK_ROWS, row_count)))
    return tasks, total_rows


def collect_results(
    results: Iterable[ChunkResult],
    total_raw: int,
    source_names: list[str],
    desc: str = "清洗 + 转换 + 分词 + 编码",
) -> EncodedDataset:
    chars = array("h")
    syls = array("h")
    flags = array("B")
    offsets = array("q", [0])
    sources = array("B")
    docs = array("q")
    drop_stats: Counter[str] = Counter()
    conv_stats: Counter[str] = Counter()
    actual_total = 0

    with tqdm(total=total_raw, desc=desc, unit="条") as pbar:
        for result in results:
            base = len(chars)
            chars.extend(result.chars)
            syls.extend(result.syls)
            flags.extend(result.flags)
            for offset in result.offsets[1:]:
                offsets.append(base + offset)
            sources.extend(result.sources)
            docs.extend(result.docs)
            drop_stats.update(result.drop_stats)
            conv_stats.update(result.conv_stats)
            actual_total += result.total_raw
            pbar.update(result.total_raw)

    return EncodedDataset(
        chars=chars,
        syls=syls,
        flags=flags,
        offsets=offsets,
        sources=sources,
        docs=docs,
        total_raw=actual_total,
        kept=len(offsets) - 1,
        drop_stats=drop_stats,
        conv_stats=conv_stats,
        source_names=source_names,
    )


@dataclass
class Split:
    chars: np.ndarray
    syls: np.ndarray
    flags: np.ndarray
    offsets: np.ndarray
    sources: np.ndarray
    docs: np.ndarray

    @property
    def rows(self) -> int:
        return len(self.offsets) - 1


def _take(
    data: EncodedDataset,
    offsets_np: np.ndarray,
    row_starts: np.ndarray,
    row_ends: np.ndarray,
    pos_mask: np.ndarray | None,
    row_idx: np.ndarray,
) -> Split:
    """按行下标抽取子集：pos_mask 为空时按连续块切片，否则按位置布尔掩码拷贝。"""
    chars_np = np.frombuffer(data.chars, dtype=np.int16)
    syls_np = np.frombuffer(data.syls, dtype=np.int16)
    flags_np = np.frombuffer(data.flags, dtype=np.uint8)
    if pos_mask is None:
        lo, hi = int(row_starts[row_idx[0]]), int(row_ends[row_idx[-1]])
        chars, syls, flags = chars_np[lo:hi], syls_np[lo:hi], flags_np[lo:hi]
        new_offsets = offsets_np[row_idx[0] : row_idx[-1] + 2] - lo
    else:
        chars = chars_np[pos_mask].copy()
        syls = syls_np[pos_mask].copy()
        flags = flags_np[pos_mask].copy()
        row_len = (row_ends - row_starts)[row_idx]
        new_offsets = np.concatenate([[0], np.cumsum(row_len)]).astype(np.int64)
    return Split(
        chars=chars,
        syls=syls,
        flags=flags,
        offsets=new_offsets,
        sources=np.asarray(data.sources, dtype=np.uint8)[row_idx].copy(),
        docs=np.asarray(data.docs, dtype=np.int64)[row_idx].copy(),
    )


def split_dataset(data: EncodedDataset, mode: str, val_ratio: float) -> tuple[Split, Split]:
    offsets = np.frombuffer(data.offsets, dtype=np.int64)
    n_rows = len(offsets) - 1
    row_starts, row_ends = offsets[:-1], offsets[1:]
    docs = np.frombuffer(data.docs, dtype=np.int64)
    all_rows = np.arange(n_rows)

    if mode == "sequential":
        # 保持顺序切分（v1 行为）：前 1-ratio 行为训练集
        split_idx = int(n_rows * (1.0 - val_ratio))
        train = _take(data, offsets, row_starts, row_ends, None, all_rows[:split_idx])
        val = _take(data, offsets, row_starts, row_ends, None, all_rows[split_idx:])
        return train, val

    # 文档级切分：同一原始行切出的段共享 doc_id，必然落在同一侧；按来源自然分层
    threshold = int(round(val_ratio * 1000))
    is_val = ((docs & 0xFFFF_FFFF) % 1000) < threshold
    row_len = row_ends - row_starts
    pos_val = np.repeat(is_val, row_len)
    train = _take(data, offsets, row_starts, row_ends, ~pos_val, all_rows[~is_val])
    val = _take(data, offsets, row_starts, row_ends, pos_val, all_rows[is_val])
    return train, val


def save_split(split: Split, source_names: list[str], out_path: Path) -> None:
    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "char_ids": torch.from_numpy(split.chars),
            "syl_ids": torch.from_numpy(split.syls),
            "flags": torch.from_numpy(split.flags),
            "offsets": torch.from_numpy(split.offsets),
            "row_source": torch.from_numpy(split.sources),
            "row_doc": torch.from_numpy(split.docs),
            "source_names": list(source_names),
        },
        out_path,
    )
    mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"已生成 {out_path} | 语段: {split.rows:,} | 总字数: {len(split.chars):,} | 体积: {mb:.1f} MB"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="清洗并编码注音语料到 train/val.pt")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR), help="注音分片目录")
    parser.add_argument("--train-out", default=str(DEFAULT_TRAIN_OUT))
    parser.add_argument("--val-out", default=str(DEFAULT_VAL_OUT))
    parser.add_argument("--vocab", default=str(VOCAB_PATH))
    parser.add_argument("--min-cjk", type=int, default=4, help="短行最少汉字数")
    parser.add_argument(
        "--split",
        choices=["doc", "sequential"],
        default="doc",
        help="doc=按 doc_id 哈希切分（默认，长行切出的段不跨 train/val）；sequential=按行序切分（v1 行为）",
    )
    parser.add_argument("--val-ratio", type=float, default=0.02)
    parser.add_argument("--limit-shards", type=int, default=0, help="只处理前 N 个分片（冒烟用）")
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"并行进程数（默认 {DEFAULT_WORKERS}；设为 1 走单进程）",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须 >= 1")
    if not 0 < args.val_ratio < 1:
        parser.error("--val-ratio 必须在 (0, 1) 之间")
    return args


def main() -> None:
    args = parse_args()
    jieba.setLogLevel(logging.WARNING)

    shards = sorted(Path(args.input_dir).glob("shard_*.parquet"))
    assert shards, f"{args.input_dir} 下未找到任何 shard_*.parquet"
    if args.limit_shards > 0:
        shards = shards[: args.limit_shards]
    tasks, total_rows = build_tasks(shards)
    source_names = [UNKNOWN_SOURCE] + collect_source_names(shards)

    print(
        f"原始语料 {total_rows:,} 条 | shard {len(shards)} 个 | "
        f"任务块 {len(tasks)} 个 | workers {args.workers} | 来源 {len(source_names) - 1} 个"
    )

    if args.workers == 1:
        ctx = build_context(args.vocab, args.min_cjk, source_names)
        results = (encode_chunk(task, ctx) for task in tasks)
        dataset = collect_results(results, total_rows, source_names)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.vocab, args.min_cjk, source_names),
        ) as executor:
            results = executor.map(_process_chunk, tasks)
            dataset = collect_results(results, total_rows, source_names)

    total_raw = dataset.total_raw
    kept = dataset.kept
    print(
        f"\n清洗统计: 原始 {total_raw:,} -> 保留 {kept:,} ({kept / max(1, total_raw) * 100:.1f}%)"
    )
    conv = dataset.conv_stats
    print(
        f"  保留样本中完成繁转简: {conv['converted_samples']:,} 条 / "
        f"{conv['converted_chars']:,} 字（其中 著→着 {conv['converted_zhe']:,} 处）"
    )
    for k, v in dataset.drop_stats.most_common():
        print(f"  淘汰 [{k:<24}]: {v:7,d} ({v / max(1, total_raw) * 100:5.2f}%)")

    if kept == 0:
        raise RuntimeError("没有保留任何样本，无法切分 train/val")

    train, val = split_dataset(dataset, args.split, args.val_ratio)
    if val.rows == 0:
        raise RuntimeError("验证集为空，请调大 --val-ratio")
    per_source = np.bincount(
        np.frombuffer(dataset.sources, dtype=np.uint8), minlength=len(source_names)
    )
    val_per_source = np.bincount(val.sources, minlength=len(source_names))
    print(f"\n切分模式 {args.split}: 训练 {train.rows:,} 行 | 验证 {val.rows:,} 行")
    for i, name in enumerate(source_names):
        if per_source[i]:
            print(
                f"  {name:<16s} 共 {per_source[i]:9,d} 行，验证集 {val_per_source[i]:8,d} 行 "
                f"({val_per_source[i] / per_source[i] * 100:.2f}%)"
            )

    save_split(train, source_names, Path(args.train_out))
    save_split(val, source_names, Path(args.val_out))

    # 抽检验证集第 1 条（带词边界标记 |）
    vocab = Vocab.load(args.vocab)
    preview_end = min(len(val.chars), 32)
    preview = "".join(
        ("|" if (int(val.flags[pos]) & FLAG_WORD_START) else "") + vocab.decode(int(val.chars[pos]))
        for pos in range(preview_end)
    )
    print(f"\n验证集分词抽检: {preview}")


if __name__ == "__main__":
    main()
