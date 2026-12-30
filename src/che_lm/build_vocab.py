"""构建 che_lm 词表与同音字表（训练、注音、编码、推理共用的唯一契约）。

汉字集合 = 《通用规范汉字表》8,105 字（保底，resources/guifan_8105.txt）
         + 语料高频补充字（不在 8,105 内、按出现次数降序），直到词表总大小达到 --target-total（默认 8960，128 的倍数）。
同音字表 = 每个字的 pypinyin 异读音 ∪ g2pW 注音字典读音，经 normalize_syl 归一成无调大陆拼音，
           与 scripts/annotate_g2pw.py 的输出严格同口径，注音结果不会因字典不一致被判为非法音节。

用法：
  uv run python -m che_lm.build_vocab                                   # 统计 data/unified -> data/vocab.json（8960）
  uv run python -m che_lm.build_vocab --target-total 9088               # 换一档
  uv run python -m che_lm.build_vocab --freq-cache data/vocab_freq.npy  # 复用上次统计的频率表
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from pypinyin import Style, pinyin

from che_lm.config import CheLMConfig
from che_lm.g2pw import normalize_syl
from che_lm.vocab import Vocab, is_hanzi

RESOURCES = Path(__file__).parent / "resources"
GUIFAN_TABLE = RESOURCES / "guifan_8105.txt"
GUIFAN_LEVELS = (3500, 3000, 1605)

# 少量 GB2312 外的高频现代口语字（8,105 字表已全部覆盖，这里只补读音）
EXTRA_READINGS = {
    "嗯": ["en"],
}

# 常见中英文标点（英文单词走 [ENG]，数字走 [NUM]，不放字母数字）
PUNCTUATION = "，。！？；：“”‘’、（）《》【】—…· ,.!?;:'\"()-_/\\@#$%&*+=<>[]{}|~"

# 23 个标准声母（不含元音，与标准全音节天然零碰撞）
INITIALS = [
    "b",
    "p",
    "m",
    "f",
    "d",
    "t",
    "n",
    "l",
    "g",
    "k",
    "h",
    "j",
    "q",
    "x",
    "zh",
    "ch",
    "sh",
    "r",
    "z",
    "c",
    "s",
    "y",
    "w",
]
INITIAL_SET = set(INITIALS)

# 频率表覆盖的码点上限（含扩展 G 区起点以下；8,105 字表最大 U+2CE93）
CODEPOINT_LIMIT = 0x30000


def load_guifan_8105(path: Path = GUIFAN_TABLE) -> list[str]:
    """读取《通用规范汉字表》8,105 字：一行一字，按一/二/三级字表顺序。"""
    chars = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(chars) == sum(GUIFAN_LEVELS) == 8105, f"字表应有 8105 字，实际 {len(chars)}"
    assert len(set(chars)) == 8105, "字表有重复字"
    assert all(len(c) == 1 and is_hanzi(c) for c in chars), "字表含非汉字或非单字行"
    return chars


def corpus_char_frequency(corpus_dirs: list[str], cache_path: Path | None = None) -> np.ndarray:
    """统计语料中每个码点的出现次数（uint64，长度 CODEPOINT_LIMIT）；有缓存直接读。"""
    if cache_path is not None and cache_path.exists():
        cached = np.load(cache_path)
        if len(cached) == CODEPOINT_LIMIT:
            return cached
        # 旧缓存的码点上限不同：按新上限补零/截断
        freq = np.zeros(CODEPOINT_LIMIT, dtype=np.int64)
        n = min(len(cached), CODEPOINT_LIMIT)
        freq[:n] = cached[:n]
        return freq
    freq = np.zeros(CODEPOINT_LIMIT, dtype=np.int64)
    for corpus_dir in corpus_dirs:
        shards = sorted(Path(corpus_dir).glob("shard_*.parquet"))
        if not shards:
            raise FileNotFoundError(f"{corpus_dir} 下没有 shard_*.parquet")
        for shard in shards:
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=20000, columns=["text"]):
                text = "".join(batch.column("text").to_pylist())
                cps = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
                cps = cps[cps < CODEPOINT_LIMIT]
                freq += np.bincount(cps, minlength=CODEPOINT_LIMIT).astype(np.int64)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache_path, freq)
    return freq


def g2pw_readings() -> dict[str, list[str]]:
    """g2pW 注音字典：字 -> 带声调数字的拼音列表（与 g2pw.api.G2PWConverter 同一份数据，不加载 ONNX）。"""
    import g2pw.api as g2pw_api

    pkg_dir = Path(g2pw_api.__file__).parent
    with open(pkg_dir / "char_bopomofo_dict.json", encoding="utf-8") as fr:
        char_bopomofo: dict[str, list[str]] = json.load(fr)
    with open(pkg_dir / "bopomofo_to_pinyin_wo_tune_dict.json", encoding="utf-8") as fr:
        b2p: dict[str, str] = json.load(fr)

    out: dict[str, list[str]] = {}
    for ch, bopomofos in char_bopomofo.items():
        pys = []
        for b in bopomofos:
            component = b2p.get(b[:-1])
            if component and b[-1] in "12345":
                pys.append(component + b[-1])
        if pys:
            out[ch] = pys
    return out


def extract_initial(syl: str) -> str | None:
    if len(syl) >= 2 and syl[:2] in ("zh", "ch", "sh"):
        return syl[:2]
    if syl and syl[0] in INITIAL_SET:
        return syl[0]
    return None


def normalize_readings(ch: str, raw_readings: list[str]) -> set[str]:
    """与注音输出同口径：去声调、ü->v、台湾口语读音修正、只保留含元音的 ASCII 音节。"""
    out = set()
    for r in raw_readings:
        s = normalize_syl(ch, r)
        if s != "-" and s.isascii() and s.isalpha() and any(v in s for v in "aoeiuv"):
            out.add(s)
    return out


def collect_readings(chars: list[str], g2pw: dict[str, list[str]]) -> dict[str, set[str]]:
    readings: dict[str, set[str]] = {}
    for ch in chars:
        raw = pinyin(ch, style=Style.NORMAL, heteronym=True, errors="ignore")
        raw_list = list(raw[0]) if raw else []
        raw_list.extend(EXTRA_READINGS.get(ch, []))
        raw_list.extend(g2pw.get(ch, []))
        readings[ch] = normalize_readings(ch, raw_list)
    return readings


def build_vocab(
    guifan: list[str],
    extras: list[str],
    readings: dict[str, set[str]],
) -> tuple[Vocab, dict[str, object]]:
    # 1. 特殊符号（固定 0..4）
    cfg = CheLMConfig()
    tokens = ["[PAD]", "[UNK]", "[SEP]", "[ENG]", "[NUM]"]
    assert (
        tokens[cfg.pad_id] == "[PAD]"
        and tokens[cfg.unk_id] == "[UNK]"
        and tokens[cfg.sep_id] == "[SEP]"
    )

    # 2. 汉字：8,105 字表按序在前，语料补充字按频率在后
    hanzi = list(guifan) + [c for c in extras if c not in set(guifan)]
    assert len(set(hanzi)) == len(hanzi), "汉字集合有重复"
    hanzi_start = len(tokens)
    tokens.extend(hanzi)

    # 3. 标点（与汉字重名的字符不重复放）
    seen = set(hanzi)
    puncts: list[str] = []
    for ch in PUNCTUATION:
        if ch not in seen:
            puncts.append(ch)
            seen.add(ch)
    tokens.extend(puncts)

    # 4. 同音字表：音节 -> 汉字 ID（含声母简拼）
    syl_to_chars: dict[str, set[int]] = {}
    full_syllables: set[str] = set()
    no_reading: list[str] = []
    for offset, ch in enumerate(hanzi):
        char_id = hanzi_start + offset
        rs = readings.get(ch, set())
        if not rs:
            no_reading.append(ch)
        for s in rs:
            full_syllables.add(s)
            syl_to_chars.setdefault(s, set()).add(char_id)
            init = extract_initial(s)
            if init is not None:
                syl_to_chars.setdefault(init, set()).add(char_id)

    sorted_syls = sorted(full_syllables)
    tokens.extend(sorted_syls)
    tokens.extend(INITIALS)

    vocab = Vocab(tokens=tokens, syl_to_chars={s: sorted(ids) for s, ids in syl_to_chars.items()})
    stats: dict[str, Any] = {
        "total": len(tokens),
        "hanzi": len(hanzi),
        "guifan": len(guifan),
        "extras": len(hanzi) - len(guifan),
        "punct": len(puncts),
        "syllables": len(sorted_syls),
        "initials": len(INITIALS),
        "no_reading": no_reading,
    }
    return vocab, stats


def fill_to_target(
    guifan: list[str],
    freq: np.ndarray,
    readings_fn,
    target_total: int,
    base_overhead: int,
) -> tuple[list[str], dict[str, set[str]], dict[str, int]]:
    """按频率降序补语料字，直到"特殊位+标点+声母+汉字+音节"总数恰好等于 target_total。

    某个字若带来新音节导致超过目标，先跳过它试下一个；语料不够时允许少于目标并报告。
    返回 (补充字列表, 全部汉字的读音表, 补充字出现次数)。"""
    in_guifan = set(guifan)
    is_hanzi_cp = np.zeros(CODEPOINT_LIMIT, dtype=bool)
    for lo, hi in ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF), (0x20000, 0x2FFFF)):
        is_hanzi_cp[lo : hi + 1] = True
    cand = np.nonzero((freq > 0) & is_hanzi_cp)[0]
    cand = cand[np.argsort(-freq[cand], kind="stable")]
    cand_chars = [chr(int(c)) for c in cand if chr(int(c)) not in in_guifan]

    readings = readings_fn(guifan)
    full_syllables: set[str] = set().union(*readings.values())
    extras: list[str] = []
    extra_freq: dict[str, int] = {}
    total = base_overhead + len(guifan) + len(full_syllables)
    if total > target_total:
        raise ValueError(f"8,105 字表本身已占 {total} > 目标 {target_total}")
    for ch in cand_chars:
        if total >= target_total:
            break
        rs = readings_fn([ch])[ch]
        new_syls = rs - full_syllables
        if total + 1 + len(new_syls) > target_total:
            continue  # 会超出目标，换下一个字
        extras.append(ch)
        readings[ch] = rs
        full_syllables |= new_syls
        extra_freq[ch] = int(freq[ord(ch)])
        total += 1 + len(new_syls)
    return extras, readings, extra_freq


def main() -> None:
    parser = argparse.ArgumentParser(description="构建词表与同音字表")
    parser.add_argument(
        "--corpus-dir",
        action="append",
        default=None,
        help="统计字频的 parquet 目录，可重复；默认 data/unified",
    )
    parser.add_argument(
        "--freq-cache", default="data/vocab_freq.npy", help="字频缓存（npy），存在则复用"
    )
    parser.add_argument(
        "--target-total", type=int, default=8960, help="词表总大小目标（128 的倍数）"
    )
    parser.add_argument("--out", default="data/vocab.json")
    args = parser.parse_args()
    if args.target_total % 128 != 0:
        print(f"警告：目标 {args.target_total} 不是 128 的倍数")
    corpus_dirs = args.corpus_dir or ["data/unified"]

    guifan = load_guifan_8105()
    g2pw = g2pw_readings()

    def readings_fn(chars: list[str]) -> dict[str, set[str]]:
        return collect_readings(chars, g2pw)

    punct_count = len({ch for ch in PUNCTUATION} - set(guifan))
    base_overhead = 5 + punct_count + len(INITIALS)
    freq = corpus_char_frequency(corpus_dirs, Path(args.freq_cache) if args.freq_cache else None)
    extras, readings, extra_freq = fill_to_target(
        guifan, freq, readings_fn, args.target_total, base_overhead
    )

    vocab, stats = build_vocab(guifan, extras, readings)
    vocab.save(args.out)

    covered = int(sum(freq[ord(c)] for c in guifan)) if len(freq) else 0
    extra_covered = sum(extra_freq.values())
    print(f"已生成 {args.out}")
    print(f"  词表总大小 : {stats['total']}（目标 {args.target_total}）")
    print(
        f"  汉字       : {stats['hanzi']} = 通用规范汉字表 {stats['guifan']} + 语料补充 {stats['extras']}"
    )
    print(
        f"  标点 {stats['punct']} | 全音节 {stats['syllables']} | 声母 {stats['initials']} | 无读音汉字 {len(stats['no_reading'])}"
    )
    if extras:
        print(
            f"  补充字出现次数：最少 {min(extra_freq.values()):,}，最多 {max(extra_freq.values()):,}；合计 {extra_covered:,}"
        )
    print(f"  8,105 字覆盖语料汉字出现 {covered:,} 次")
    if stats["total"] != args.target_total:
        print(f"  警告：语料候选字不足，未填满到目标（差 {args.target_total - stats['total']}）")
    if stats["no_reading"]:
        print(f"  无读音汉字示例: {''.join(stats['no_reading'][:20])}")
    for sample_syl in ("shi", "ji", "lv", "zh"):
        cids = vocab.homophones(sample_syl)
        preview = "".join(vocab.decode(i) for i in cids[:12])
        print(f"  [{sample_syl:<3}] 同音字 {len(cids):3d} 个: {preview}...")
    sizes = Counter(len(v) for v in vocab.syl_to_char_ids.values())
    print(f"  同音字组规模分布（前 6）: {sorted(sizes.items())[:6]}")


if __name__ == "__main__":
    main()
