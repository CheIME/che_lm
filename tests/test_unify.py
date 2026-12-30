from che_lm.unify import (
    MAX_CHARS,
    Unifier,
    count_cjk,
    doc_id_of,
    norm_key,
    normalize_compat_ideographs,
    split_long,
)


def test_norm_key_strips_punct_and_case() -> None:
    assert norm_key("你好，World！") == "你好world"
    assert count_cjk("你好 abc") == 2


def test_doc_id_is_int64() -> None:
    for text in ("", "你好", "a" * 5000):
        v = doc_id_of(text)
        assert -(2**63) <= v < 2**63
        assert isinstance(v, int)


def test_compat_ideographs_are_normalized_to_canonical_forms() -> None:
    # 兼容区异体字（规范字表里 7 个无读音字）→ 规范码位，等长替换
    assert normalize_compat_ideographs("不是了，行理年") == "不是了，行理年"
    assert normalize_compat_ideographs("普通文本不变") == "普通文本不变"
    kept = Unifier().process("不知道了", "s")
    assert [t for t, _ in kept] == ["不知道了"]


def test_split_long_packs_sentences_and_merges_tail() -> None:
    sent = "这是一个用来测试的句子。" * 10  # 120 字一句
    text = (sent * 3)[:-1] + "尾巴。"  # 360 + 3 字，最后一段只有 3 字
    pieces = split_long(text)
    assert pieces, "应有输出"
    assert all(len(p) <= MAX_CHARS for p in pieces[:-1])
    # 尾部 "尾巴。"（3 字）应并入上一段而不是丢弃，也不会超过 TAIL_MAX
    assert pieces[-1].endswith("尾巴。")
    assert len(pieces[-1]) <= 240
    assert "".join(pieces) == text, "切分不应丢字"


def test_split_long_hard_cuts_unpunctuated_run() -> None:
    text = "字" * 450
    pieces = split_long(text)
    assert [len(p) for p in pieces] == [200, 200, 50]
    assert "".join(pieces) == text


def test_split_long_splits_overlong_sentence_by_clause() -> None:
    text = "前导短句。" + "，".join(f"第{i}条内容" for i in range(60)) + "。"
    pieces = split_long(text)
    assert "".join(pieces) == text
    assert all(len(p) <= MAX_CHARS for p in pieces[:-1])
    assert all(p.endswith("。") or "，" in p for p in pieces)


def test_unifier_short_rows() -> None:
    u = Unifier()
    assert u.process("好的。", "mnbvc_subtitle") == []  # 2 个汉字 -> 丢弃
    kept = u.process("今天天气好", "mnbvc_subtitle")  # 5 个汉字，<24 字，原样保留
    assert [t for t, _ in kept] == ["今天天气好"]
    assert u.stats.sources["mnbvc_subtitle"].short_drop == 1
    assert u.stats.sources["mnbvc_subtitle"].short_kept == 1


def test_unifier_passthrough_and_long_split_share_doc_id() -> None:
    u = Unifier()
    mid = "中" * 100 + "。"
    assert [t for t, _ in u.process(mid, "s")] == [mid]

    long_text = "这是一个完整句子。" * 40  # 360 字
    kept = u.process(long_text, "s")
    assert len(kept) > 1
    assert len({d for _, d in kept}) == 1, "同一原始行切出的段共享 doc_id"
    assert all(len(t) <= MAX_CHARS for t, _ in kept)
    assert "".join(t for t, _ in kept) == long_text
    assert u.stats.sources["s"].long_rows == 1


def test_unifier_dedups_across_sources_first_wins() -> None:
    u = Unifier()
    row = "这段内容会在两个来源里出现，用来测试跨源去重。"
    assert len(u.process(row, "zhihu_kol")) == 1
    assert u.process(row, "mnbvc_zhihu") == []
    # 标点/空白/大小写差异视为同一行
    assert u.process("这段内容会在两个来源里出现, 用来测试跨源去重!", "mnbvc_zhihu") == []
    st = u.stats.sources["mnbvc_zhihu"]
    assert st.dup == 2
    assert u.stats.cross_dup[("mnbvc_zhihu", "zhihu_kol")] == 2
    assert u.stats.out_rows == 1
