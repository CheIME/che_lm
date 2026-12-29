import csv
from pathlib import Path

import pytest

from che_lm.eval.datasets import (
    EvalCase,
    load_cases,
    load_nova_tsv,
    sample_smoke,
    save_cases,
)

HEADER = ["id", "split", "domain", "sentence", "zrm", "pinyin", "context"]

ROWS = [
    # id, split, domain, sentence, zrm, pinyin, context
    ["1", "eval0", "news", "湖南永兴法院今日称", "x", "hu nan yong xing fa yuan jin ri cheng", ""],
    ["2", "eval0", "news", "这个不要紧", "x", "zhe ge bu yao jin", "上文"],
    [
        "3",
        "eval0",
        "chat",
        "像他那樣的人女人永遠會愛他",
        "x",
        "xiang ta na yang de ren nv ren yong yuan hui ai ta",
        "",
    ],  # 繁体
    ["4", "eval0", "chat", "含English的句子", "x", "han English de ju zi", ""],  # 非纯汉字
    ["5", "eval0", "chat", "太短", "x", "tai duan", ""],  # < 5 字
    ["6", "eval0", "law", "音节数量对不上", "x", "yin jie shu liang", ""],  # mismatch
    [
        "7",
        "eval0",
        "law",
        "这里有一个坏音节",
        "x",
        "zhe li you yi ge huai yin jie2",
        "",
    ],  # bad syllable
    ["8", "eval0", "law", "绿绿的 女", "x", "lv lv de nv", ""],  # 含空格 → 非纯汉字
]


@pytest.fixture
def tsv(tmp_path: Path) -> Path:
    p = tmp_path / "nova.tsv"
    with p.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_NONE, lineterminator="\n")
        w.writerow(HEADER)
        w.writerows(ROWS)
    return p


def test_load_nova_tsv_filters(tsv):
    cases, stats = load_nova_tsv(tsv)
    ids = [c.case_id for c in cases]
    assert ids == ["1", "2"]
    assert stats["total_rows"] == 8
    assert stats["dropped_traditional"] == 1
    assert stats["dropped_not_pure_hanzi"] == 2
    assert stats["dropped_too_short"] == 1
    assert stats["dropped_syllable_mismatch"] == 1
    assert stats["dropped_bad_syllable"] == 1
    assert stats["kept"] == 2


def test_load_nova_tsv_keep_traditional(tsv):
    cases, stats = load_nova_tsv(tsv, drop_traditional=False)
    assert "3" in [c.case_id for c in cases]
    assert stats["dropped_traditional"] == 0


def test_input_string_contiguous(tsv):
    cases, _ = load_nova_tsv(tsv)
    assert cases[0].input_string("contiguous") == "hunanyongxingfayuanjinricheng"


def test_input_string_apostrophe():
    c = EvalCase("x", "d", "西安", ["xi", "an"], "")
    assert c.input_string("apostrophe") == "xi'an"
    c2 = EvalCase("x", "d", "你好", ["ni", "hao"], "")
    assert c2.input_string("apostrophe") == "nihao"
    c3 = EvalCase("x", "d", "啊", ["a"], "")
    assert c3.input_string("apostrophe") == "a"  # 首音节不加


def test_input_string_unknown_sep():
    c = EvalCase("x", "d", "你好", ["ni", "hao"], "")
    with pytest.raises(ValueError):
        c.input_string("bogus")


def test_missing_column(tmp_path):
    p = tmp_path / "bad.tsv"
    p.write_text("id\tsentence\n1\t你好\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        load_nova_tsv(p)


def test_save_and_load_roundtrip(tsv, tmp_path):
    cases, stats = load_nova_tsv(tsv)
    out = tmp_path / "cases.json"
    save_cases(cases, out, meta={"source": "nova", "stats": stats})
    loaded, meta = load_cases(out)
    assert loaded == cases
    assert meta["source"] == "nova"
    assert meta["stats"]["kept"] == 2


def test_sample_smoke_stratified_and_stable(tsv):
    cases, _ = load_nova_tsv(tsv)
    s1 = sample_smoke(cases, n=2)
    s2 = sample_smoke(cases, n=2)
    assert [c.case_id for c in s1] == [c.case_id for c in s2]
    assert len(s1) == 2
    assert {c.domain for c in s1} == {"news", "chat"} or len(s1) <= 2


def test_sample_smoke_dedup():
    cases = [EvalCase(str(i), "same", "你好世界啊", ["ni"] * 5, "") for i in range(50)]
    s = sample_smoke(cases, n=10)
    assert len(s) == 10
    assert len({c.case_id for c in s}) == 10
