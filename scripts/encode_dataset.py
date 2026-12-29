from __future__ import annotations

import argparse
import logging
import os
import re
import warnings
from array import array
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

with warnings.catch_warnings():
    # jieba 0.42.1 导入时会触发 pkg_resources 弃用警告；默认 16 个 worker 会重复 16 遍
    warnings.filterwarnings(
        "ignore", message="pkg_resources is deprecated.*", category=UserWarning
    )
    import jieba
import numpy as np
import pyarrow.parquet as pq
from opencc import OpenCC
from tqdm import tqdm

# torch 仅主进程落盘时使用：移到 save_split 内延迟导入，避免 Windows spawn 的
# 每个 worker 都加载 torch，白白占用大量内存导致并行时 MemoryError。
from che_lm.config import CheLMConfig
from che_lm.vocab import Vocab

ANNOTATED_DIR = Path("data/annotated")
VOCAB_PATH = Path("data/vocab.json")
TRAIN_PATH = Path("data/train.pt")
VAL_PATH = Path("data/val.pt")
VAL_RATIO = 0.02
CHUNK_ROWS = 10_000
DEFAULT_WORKERS = min(16, os.cpu_count() or 1)

# 位置边界位标志（存进 uint8 flags）
FLAG_WORD_START = 1 << 0  # 词首（允许作为拼音输入起点）
FLAG_WORD_END = 1 << 1  # 词尾（允许作为完整词输入终点）
FLAG_CLAUSE_START = 1 << 2  # 段首或分句标点之后（允许作为 zero_ctx 冷启动起点）

# 连续汉字 | 连续英文 | 连续数字 | 单个其他字符
TOKEN_RE = re.compile(r"[\u4e00-\u9fff]+|[A-Za-z]+|[0-9]+|.")

# 触发新分句边界的标点
CLAUSE_PUNCT = set("，。！？；：,!?;\n“”‘’\"'（）()【】《》—…")
NORMAL_PUNCT = set("，。！？；：、,.")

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


@dataclass
class ChunkResult:
    chars: array
    syls: array
    flags: array
    offsets: array
    total_raw: int
    drop_stats: Counter[str]
    conv_stats: Counter[str]


@dataclass
class EncodedDataset:
    chars: array
    syls: array
    flags: array
    offsets: array
    total_raw: int
    kept: int
    drop_stats: Counter[str]
    conv_stats: Counter[str]


def check_text_quality(text: str, pys: list[str]) -> str | None:
    """在简体文本上质检；返回 None 表示通过，否则返回淘汰原因。"""
    n = len(text)
    if n < 24:
        return "too_short"

    # 1. 黑词与明显港台词
    for kw in SPAM_KEYWORDS:
        if kw in text:
            return "spam_keyword"
    for kw in TW_MARKERS:
        if kw in text:
            return "tw_marker"

    # 兜底：正常流程下 著(zhe) 已转成 着、麽 已转成 么，这里拦住异常残留
    for ch, py in zip(text, pys):
        if ch == "著" and py in ZHE_READINGS:
            return "tw_zhe"
        if ch == "麽":
            return "tw_mo"

    # 2. 异常符号堆砌与字符刷屏
    if len(BAD_SEP_RE.findall(text)) >= 4:
        return "seo_sep"
    if REPEAT_CHAR_RE.search(text):
        return "repeat_spam"

    # 3. 长段落缺少正常句读（常见于导航栏/SEO 关键词堆砌）
    punct_cnt = sum(1 for ch in text if ch in NORMAL_PUNCT)
    if n >= 55 and punct_cnt == 0:
        return "no_punct_long"
    if punct_cnt / n > 0.25:
        return "too_much_punct"

    return None


def simplify_text(text: str, pys: list[str], cc: OpenCC) -> tuple[str | None, int]:
    """先按读音把“著”转成“着”，再整体做 OpenCC t2s 繁转简。

    先转“著->着”是为了让 t2s 的词语规则也能生效（例如“藉著”先变“藉着”，
    再被 t2s 转成“借着”）。返回 (简体文本, 著->着 次数)；长度变化返回 (None, 0)。
    """
    pre_chars: list[str] = []
    zhe_converted = 0
    for ch, py in zip(text, pys):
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

    reason = check_text_quality(simplified, pys)
    if reason is not None:
        drop_stats[reason] += 1
        return None

    changed_positions: set[int] = set()
    if simplified != text:
        changed_positions = {
            i
            for i, (before, after) in enumerate(zip(text, simplified))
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

        if "\u4e00" <= ch0 <= "\u9fff":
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
                    cid = char_id_table[ord(ch)]
                    sid = token_to_id.get(pys[pos], 0)
                    homophones = homophone_sets.get(sid)
                    valid_syl = (
                        cid != unk_id
                        and homophones is not None
                        and cid in homophones
                    )

                    is_converted_pos = (
                        bool(changed_positions) and pos in changed_positions
                    )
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
            cid = (
                char_id_table[code]
                if code < len(char_id_table)
                else token_to_id.get(seg, unk_id)
            )
            if cid == unk_id:
                unk_cnt += 1
            char_ids.append(cid)
            syl_ids.append(0)
            flags.append(0)
            prev_is_clause_boundary = seg in CLAUSE_PUNCT

    total_len = len(char_ids)
    if total_len < 20 or cjk_total < 16:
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

    # 乱码/生僻古文/随机词堆拦截：单字词占比过高直接淘汰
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


def build_context(vocab_path: str | Path = VOCAB_PATH) -> EncodeContext:
    jieba.setLogLevel(logging.WARNING)
    jieba.initialize()

    cfg = CheLMConfig()
    vocab = Vocab.load(vocab_path)
    assert len(vocab) < 32768, "词表超过 int16 上限"
    return EncodeContext(
        cfg=cfg,
        vocab=vocab,
        cc=OpenCC("t2s"),
        homophone_sets={
            sid: set(cids) for sid, cids in vocab.syl_to_char_ids.items()
        },
        char_id_table=_build_char_id_table(vocab, cfg.unk_id),
    )


def encode_chunk(task: tuple[str, int, int], ctx: EncodeContext) -> ChunkResult:
    shard_path, start, stop = task
    table = pq.read_table(shard_path, columns=["text", "pinyins"])
    row_count = table.num_rows
    stop = min(stop, row_count)
    if start > 0 or stop < row_count:
        table = table.slice(start, max(0, stop - start))

    texts = table.column("text").to_pylist()
    pinyins = table.column("pinyins").to_pylist()

    chars = array("h")
    syls = array("h")
    flags = array("B")
    offsets = array("q", [0])
    drop_stats: Counter[str] = Counter()
    conv_stats: Counter[str] = Counter()
    total_raw = 0

    for text, pinyins_str in zip(texts, pinyins):
        total_raw += 1
        item = encode_pair(text, pinyins_str, ctx, drop_stats, conv_stats)
        if item is None:
            continue
        char_ids, syl_ids, item_flags = item
        chars.extend(char_ids)
        syls.extend(syl_ids)
        flags.extend(item_flags)
        offsets.append(len(chars))

    return ChunkResult(
        chars=chars,
        syls=syls,
        flags=flags,
        offsets=offsets,
        total_raw=total_raw,
        drop_stats=drop_stats,
        conv_stats=conv_stats,
    )


_WORKER_CTX: EncodeContext | None = None


def _init_worker(vocab_path: str) -> None:
    global _WORKER_CTX
    _WORKER_CTX = build_context(vocab_path)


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
    desc: str = "清洗 + 转换 + 分词 + 编码",
) -> EncodedDataset:
    chars = array("h")
    syls = array("h")
    flags = array("B")
    offsets = array("q", [0])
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
            drop_stats.update(result.drop_stats)
            conv_stats.update(result.conv_stats)
            actual_total += result.total_raw
            pbar.update(result.total_raw)

    return EncodedDataset(
        chars=chars,
        syls=syls,
        flags=flags,
        offsets=offsets,
        total_raw=actual_total,
        kept=len(offsets) - 1,
        drop_stats=drop_stats,
        conv_stats=conv_stats,
    )


def save_split(
    chars: array,
    syls: array,
    flags: array,
    offsets: array,
    out_path: Path,
) -> None:
    import torch

    torch.save(
        {
            "char_ids": torch.from_numpy(
                np.frombuffer(chars, dtype=np.int16).copy()
            ),
            "syl_ids": torch.from_numpy(
                np.frombuffer(syls, dtype=np.int16).copy()
            ),
            "flags": torch.from_numpy(
                np.frombuffer(flags, dtype=np.uint8).copy()
            ),
            "offsets": torch.from_numpy(
                np.frombuffer(offsets, dtype=np.int64).copy()
            ),
        },
        out_path,
    )
    mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"已生成 {out_path} | 语段: {len(offsets) - 1:,} | 总字数: {len(chars):,} | 体积: {mb:.1f} MB"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="清洗并编码注音语料到 train/val.pt")
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"并行进程数（默认 {DEFAULT_WORKERS}；设为 1 走单进程）",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers 必须 >= 1")
    return args


def main() -> None:
    args = parse_args()
    jieba.setLogLevel(logging.WARNING)

    shards = sorted(ANNOTATED_DIR.glob("shard_*.parquet"))
    assert shards, f"{ANNOTATED_DIR} 下未找到任何 shard_*.parquet"
    tasks, total_rows = build_tasks(shards)

    print(
        f"原始语料 {total_rows:,} 条 | shard {len(shards)} 个 | "
        f"任务块 {len(tasks)} 个 | workers {args.workers}"
    )

    if args.workers == 1:
        ctx = build_context()
        results = (encode_chunk(task, ctx) for task in tasks)
        dataset = collect_results(results, total_rows)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(str(VOCAB_PATH),),
        ) as executor:
            results = executor.map(_process_chunk, tasks)
            dataset = collect_results(results, total_rows)

    total_raw = dataset.total_raw
    kept = dataset.kept
    print(
        f"\n清洗统计: 原始 {total_raw:,} -> 保留 {kept:,} "
        f"({kept / max(1, total_raw) * 100:.1f}%)"
    )
    conv = dataset.conv_stats
    print(
        f"  保留样本中完成繁转简: {conv['converted_samples']:,} 条 / "
        f"{conv['converted_chars']:,} 字（其中 著→着 {conv['converted_zhe']:,} 处）"
    )
    for k, v in dataset.drop_stats.most_common():
        print(
            f"  淘汰 [{k:<24}]: {v:7,d} ({v / max(1, total_raw) * 100:5.2f}%)"
        )

    if kept == 0:
        raise RuntimeError("没有保留任何样本，无法切分 train/val")

    # 保持顺序切分，避免同一篇文章的相邻段落泄露到验证集
    split_idx = int(kept * (1.0 - VAL_RATIO))
    split_char = int(dataset.offsets[split_idx])

    train_offsets = dataset.offsets[: split_idx + 1]
    val_offsets = array(
        "q", (offset - split_char for offset in dataset.offsets[split_idx:])
    )

    save_split(
        dataset.chars[:split_char],
        dataset.syls[:split_char],
        dataset.flags[:split_char],
        train_offsets,
        TRAIN_PATH,
    )
    save_split(
        dataset.chars[split_char:],
        dataset.syls[split_char:],
        dataset.flags[split_char:],
        val_offsets,
        VAL_PATH,
    )

    # 抽检验证集第 1 条（带词边界标记 |）
    vocab = Vocab.load(VOCAB_PATH)
    preview_end = min(int(dataset.offsets[split_idx + 1]), split_char + 32)
    preview = "".join(
        ("|" if (dataset.flags[pos] & FLAG_WORD_START) else "")
        + vocab.decode(int(dataset.chars[pos]))
        for pos in range(split_char, preview_end)
    )
    print(f"\n验证集分词抽检: {preview}")


if __name__ == "__main__":
    main()
