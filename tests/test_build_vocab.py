import numpy as np

from che_lm import build_vocab as bv
from che_lm.vocab import is_hanzi


def test_guifan_table_is_complete_and_ordered() -> None:
    chars = bv.load_guifan_8105()
    assert len(chars) == 8105 and len(set(chars)) == 8105
    assert all(is_hanzi(c) for c in chars)
    # 一/二/三级字表边界（按公布字序）
    assert chars[0] == "一" and chars[3499] == "矗" and chars[3500] == "乂"
    assert chars[6499] == "齉" and chars[6500] == "亍"  # 二级末字 / 三级首字
    # 三级字表含扩展 A 与扩展 B–F 区字，窄区间 U+4E00–9FFF 会漏掉它们
    assert sum(0x3400 <= ord(c) <= 0x4DBF for c in chars) == 77
    assert sum(ord(c) > 0xFFFF for c in chars) == 196


def test_is_hanzi_covers_extension_blocks() -> None:
    assert is_hanzi("啊") and is_hanzi("㧐") and is_hanzi("𫓹")
    assert not is_hanzi("a") and not is_hanzi("，") and not is_hanzi("ab")


def test_reading_less_hanzi_are_exactly_the_compat_ideographs() -> None:
    from che_lm.vocab import Vocab

    vocab = Vocab.load("data/vocab.json")
    rl = vocab.reading_less_hanzi
    assert len(rl) == 7
    assert all(0xF900 <= ord(c) <= 0xFAFF for c in rl)
    # 常见字都有读音
    assert not ({"行", "的", "嗯", "𫓹"} & rl)


def test_readings_union_pypinyin_and_g2pw_dictionary() -> None:
    g2pw = bv.g2pw_readings()
    assert "行" in g2pw and "𫓹" in g2pw
    r = bv.collect_readings(["行", "的", "嗯", "𫓹"], g2pw)
    assert {"xing", "hang", "heng"} <= r["行"]  # heng 来自 g2pW 字典，pypinyin 没有
    assert {"de", "di"} <= r["的"]
    assert "en" in r["嗯"]  # EXTRA_READINGS
    assert r["𫓹"] == {"ji"}


def test_fill_hits_target_exactly_and_sorts_by_frequency() -> None:
    guifan = bv.load_guifan_8105()
    in_table = set(guifan)
    g2pw = bv.g2pw_readings()
    freq = np.zeros(bv.CODEPOINT_LIMIT, dtype=np.int64)
    cands = [chr(0x3400 + i) for i in range(2000) if chr(0x3400 + i) not in in_table]
    for i, c in enumerate(cands):
        freq[ord(c)] = 1000 - i  # 频率递减

    punct = len({ch for ch in bv.PUNCTUATION} - in_table)
    extras, readings, extra_freq = bv.fill_to_target(
        guifan, freq, lambda cs: bv.collect_readings(cs, g2pw), 8960, 5 + punct + len(bv.INITIALS)
    )
    vocab, stats = bv.build_vocab(guifan, extras, readings)
    assert stats["total"] == 8960
    assert stats["guifan"] == 8105
    assert [extra_freq[c] for c in extras] == sorted((extra_freq[c] for c in extras), reverse=True)
    # 特殊 token 固定在 0..4，词表 id 与 Vocab 内部映射一致
    assert vocab.token_to_id["[PAD]"] == 0 and vocab.token_to_id["[NUM]"] == 4
    # 每个字的每个读音都能在同音字表里找到自己（注音输出永远合法）
    for c in guifan + extras:
        cid = vocab.token_to_id[c]
        for s in readings[c]:
            assert cid in vocab.homophones(s), (c, s)


def test_frequency_cache_is_reused_and_resized(tmp_path) -> None:
    cache = tmp_path / "f.npy"
    old = np.arange(100, dtype=np.int64)
    np.save(cache, old)
    freq = bv.corpus_char_frequency(["data/unified"], cache)
    assert len(freq) == bv.CODEPOINT_LIMIT and freq[99] == 99 and freq[100] == 0
