from collections import defaultdict
from pypinyin import Style, pinyin

from che_lm.config import CheLMConfig
from che_lm.vocab import Vocab

# 少量 GB2312 外的高频现代口语字
EXTRA_HANZI = "嗯啰囧撸哒喵诶"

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

# 补齐个别词典里只有鼻音标法(ng/n)、但实际打字按全拼打的字
EXTRA_READINGS = {
    "嗯": ["en"],
}


def load_gb2312_hanzi() -> list[str]:
    """利用 Python 内置 gb2312 编解码器提取一二级 6,763 个常用简体汉字"""
    chars: list[str] = []
    for b1 in range(0xB0, 0xF8):  # 16..87 区（全为汉字区）
        for b2 in range(0xA1, 0xFF):  # 01..94 位
            try:
                chars.append(bytes([b1, b2]).decode("gb2312"))
            except UnicodeDecodeError:
                continue
    return chars


def extract_initial(syl: str) -> str | None:
    if len(syl) >= 2 and syl[:2] in ("zh", "ch", "sh"):
        return syl[:2]
    if syl and syl[0] in INITIAL_SET:
        return syl[0]
    return None


def main() -> None:
    cfg = CheLMConfig()

    # 1. 特殊符号（固定 0..4）
    tokens = ["[PAD]", "[UNK]", "[SEP]", "[ENG]", "[NUM]"]
    assert tokens[cfg.pad_id] == "[PAD]"
    assert tokens[cfg.unk_id] == "[UNK]"
    assert tokens[cfg.sep_id] == "[SEP]"

    # 2. 汉字（去重保序）
    hanzi = load_gb2312_hanzi()
    seen = set(hanzi)
    for ch in EXTRA_HANZI:
        if ch not in seen:
            hanzi.append(ch)
            seen.add(ch)

    hanzi_start = len(tokens)
    tokens.extend(hanzi)

    # 3. 标点
    puncts: list[str] = []
    for ch in PUNCTUATION:
        if ch not in seen:
            puncts.append(ch)
            seen.add(ch)
    tokens.extend(puncts)

    # 4. 遍历汉字的多音字读音，收集所有合法全音节并反建“音节 -> 同音字 ID”表
    syl_to_chars: dict[str, set[int]] = defaultdict(set)
    full_syllables: set[str] = set()

    for offset, ch in enumerate(hanzi):
        char_id = hanzi_start + offset
        raw = pinyin(ch, style=Style.NORMAL, heteronym=True, errors="ignore")
        readings = list(raw[0]) if raw else []
        readings.extend(EXTRA_READINGS.get(ch, []))

        for r in readings:
            s = r.strip().lower().replace("ü", "v")
            # 合法标准全音节必须全 ASCII 字母且包含元音（过滤掉 ng/m/n 等非标准口语拟声）
            if not (s.isascii() and s.isalpha() and any(v in s for v in "aoeiuv")):
                continue
            full_syllables.add(s)
            syl_to_chars[s].add(char_id)

            init = extract_initial(s)
            if init is not None:
                syl_to_chars[init].add(char_id)

    sorted_syls = sorted(full_syllables)
    tokens.extend(sorted_syls)
    tokens.extend(INITIALS)

    vocab = Vocab(
        tokens=tokens,
        syl_to_chars={s: sorted(ids) for s, ids in syl_to_chars.items()},
    )
    out_path = "data/vocab.json"
    vocab.save(out_path)

    # 5. 肉眼抽检几个典型音节
    print(f"已生成 {out_path}")
    print(f"  总词表大小 : {len(vocab)}")
    print(f"  汉字数     : {len(hanzi)}")
    print(f"  标点数     : {len(puncts)}")
    print(f"  全音节数   : {len(sorted_syls)}")
    print(f"  单声母数   : {len(INITIALS)}")
    for sample_syl in ("shi", "ji", "lv", "zh"):
        cids = vocab.homophones(sample_syl)
        preview = "".join(vocab.decode(i) for i in cids[:12])
        print(f"  [{sample_syl:<3}] 同音字 {len(cids):3d} 个: {preview}...")


if __name__ == "__main__":
    main()
