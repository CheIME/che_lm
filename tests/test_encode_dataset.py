import sys
from array import array
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让 scripts/ 可导入

from che_lm.unify import doc_id_of  # noqa: E402
from scripts.encode_dataset import (  # noqa: E402
    UNKNOWN_SOURCE,
    EncodedDataset,
    build_context,
    check_text_quality,
    encode_pair,
    split_dataset,
)


def _pys(text: str) -> list[str]:
    return ["shi"] * len(text)


def test_quality_short_rows_pass_with_min_cjk() -> None:
    assert check_text_quality("好的。", _pys("好的。"), min_cjk=4) == "too_short"
    assert check_text_quality("今天天气好。", _pys("今天天气好。"), min_cjk=4) is None
    # 短行标点占比高（2/6）但 n < 12，不做占比过滤
    assert check_text_quality("好的，谢谢。", _pys("好的，谢谢。"), min_cjk=4) is None
    # 长行标点占比过高仍淘汰
    long_noisy = "好，" * 12
    assert check_text_quality(long_noisy, _pys(long_noisy), min_cjk=4) == "too_much_punct"


def test_quality_newline_counts_as_punct() -> None:
    text = ("今天天气真好" * 10) + "\n" + ("我们出去走走" * 10)  # 120+ 字只有 1 个换行
    assert check_text_quality(text, _pys(text), min_cjk=4) is None
    flat = text.replace("\n", "")
    assert check_text_quality(flat, _pys(flat), min_cjk=4) == "no_punct_long"


def test_encode_drops_rows_with_reading_less_hanzi() -> None:
    ctx = build_context()
    assert "不" in ctx.reading_less
    drop: Counter[str] = Counter()
    # 含兼容区异体字（没有读音）的语段整体丢弃，而不是留一个永远预测不出的上下文 token
    assert encode_pair("不知道了这件事", "- zhi dao le zhe jian shi", ctx, drop, Counter()) is None
    assert drop["no_reading_char"] == 1
    # 正常短行照常通过
    ok = encode_pair("不知道了这件事", "bu zhi dao le zhe jian shi", ctx, Counter(), Counter())
    assert ok is not None and len(ok[0]) == 7


def _make_dataset(rows: list[tuple[list[int], int, int]]) -> EncodedDataset:
    chars = array("h")
    syls = array("h")
    flags = array("B")
    offsets = array("q", [0])
    sources = array("B")
    docs = array("q")
    for ids, src, doc in rows:
        chars.extend(ids)
        syls.extend(ids)
        flags.extend([0] * len(ids))
        offsets.append(len(chars))
        sources.append(src)
        docs.append(doc)
    return EncodedDataset(
        chars=chars,
        syls=syls,
        flags=flags,
        offsets=offsets,
        sources=sources,
        docs=docs,
        total_raw=len(rows),
        kept=len(rows),
        drop_stats={},
        conv_stats={},
        source_names=[UNKNOWN_SOURCE, "a", "b"],
    )


def test_split_doc_keeps_document_together_and_matches_ratio() -> None:
    # 构造 200 个文档，每个文档 2 段（共享 doc_id）；doc_id 用真实哈希，分桶才均匀
    rows = []
    for doc in range(200):
        doc_id = doc_id_of(f"文档 {doc}")
        rows.append(([1, 2, 3], 1, doc_id))
        rows.append(([4, 5], 2, doc_id))
    data = _make_dataset(rows)
    train, val = split_dataset(data, "doc", val_ratio=0.1)
    assert train.rows + val.rows == 400
    # 同一 doc_id 的两段必须在同一侧
    train_docs = set(train.docs.tolist())
    val_docs = set(val.docs.tolist())
    assert not (train_docs & val_docs)
    assert all((train.docs == d).sum() in (0, 2) for d in train_docs)
    # 哈希分桶比例接近 10%（200 个文档，允许 ±5）
    assert abs(len(val_docs) - 20) <= 5
    # 内容可重建：offsets 与 chars 长度一致
    assert int(train.offsets[-1]) == len(train.chars)
    assert int(val.offsets[-1]) == len(val.chars)
    assert len(train.sources) == train.rows


def test_split_sequential_is_v1_behaviour() -> None:
    rows = [([i, i + 1], 1, i) for i in range(100)]
    data = _make_dataset(rows)
    train, val = split_dataset(data, "sequential", val_ratio=0.1)
    assert train.rows == 90 and val.rows == 10
    assert train.chars[0] == 0 and val.chars[0] == 90
    assert np.array_equal(train.offsets, np.arange(0, 181, 2))
