from che_lm.eval.metrics import (
    SentenceResult,
    is_traditional,
    levenshtein,
    normalize,
    paired_bootstrap_cer,
    score,
    wilson_ci,
)


def test_levenshtein_basic():
    assert levenshtein("", "") == 0
    assert levenshtein("abc", "") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("你好世界", "你好世界") == 0
    assert levenshtein("你好世界", "你好") == 2
    assert levenshtein("你好", "你好世界") == 2
    assert levenshtein("abcd", "acbd") == 2  # 换位算 2 步


def test_normalize_strict_vs_default():
    assert normalize(" 她它的其它 ", strict=True) == "她它的其它"
    assert normalize("她它的其它") == "他他的其他"
    assert normalize("高兴地跑得快") == "高兴的跑的快"


def test_is_traditional():
    assert is_traditional("像他那樣的人女人永遠會愛他")
    assert not is_traditional("像他那样的人女人永远会爱他")
    assert not is_traditional("你好世界")


def test_wilson_ci_bounds():
    assert wilson_ci(0, 0) == (0.0, 0.0)
    lo, hi = wilson_ci(50, 100)
    assert lo < 0.5 < hi
    assert abs((hi - lo) - 0.196) < 0.01  # p=0.5, n=100 约 ±9.8 点
    lo0, hi0 = wilson_ci(0, 10)
    assert lo0 == 0.0 and hi0 < 0.35


def _r(i, gold, pred, ok=True, domain="d", reason=""):
    return SentenceResult(case_id=str(i), domain=domain, gold=gold, pred=pred, ok=ok, reason=reason)


def test_score_perfect():
    rs = [_r(1, "你好世界", "你好世界"), _r(2, "今天天气不错", "今天天气不错")]
    s = score(rs)
    assert s["overall"]["n"] == 2
    assert s["overall"]["correct"] == 2
    assert s["overall"]["ser"] == 0.0
    assert s["overall"]["cer"] == 0.0


def test_score_counts_failures_as_full_error():
    rs = [
        _r(1, "你好世界", "你好世界"),
        _r(2, "今天天气不错", "", ok=False, reason="decode_failed"),
    ]
    s = score(rs)
    assert s["overall"]["n"] == 2
    assert s["overall"]["correct"] == 1
    assert s["overall"]["ser"] == 0.5
    assert s["overall"]["edits"] == 6
    assert s["overall"]["chars"] == 10
    assert abs(s["overall"]["cer"] - 0.6) < 1e-9


def test_score_cer_can_exceed_one():
    # 预测比金句长得多：编辑距离 > 金句字数，CER > 1
    rs = [_r(1, "你好", "你好世界再见")]
    s = score(rs)
    assert s["overall"]["edits"] == 4
    assert s["overall"]["chars"] == 2
    assert s["overall"]["cer"] == 2.0


def test_score_normalization_applied():
    # 她→他 归一化后算对
    rs = [_r(1, "她走了", "他走了")]
    assert score(rs)["overall"]["correct"] == 1
    assert score(rs, strict=True)["overall"]["correct"] == 0


def test_score_by_domain():
    rs = [_r(1, "你好世界", "你好世界", domain="a"), _r(2, "你好世界", "再见", domain="b")]
    s = score(rs)
    assert set(s["by_domain"]) == {"a", "b"}
    assert s["by_domain"]["a"]["correct"] == 1
    assert s["by_domain"]["b"]["correct"] == 0


def test_paired_bootstrap_sign():
    a = [_r(1, "你好世界", "你好世界"), _r(2, "天气不错", "天气不错")]
    b = [_r(1, "你好世界", "你好时间"), _r(2, "天气不错", "天气不错")]
    out = paired_bootstrap_cer(a, b, n_boot=200)
    # a 比 b 好，ΔCER = CER_a − CER_b < 0
    assert out["delta_cer"] < 0
    lo, hi = out["ci95"]
    assert lo <= out["delta_cer"] <= hi


def test_paired_bootstrap_no_overlap():
    a = [_r(1, "你好", "你好")]
    b = [_r(2, "世界", "世界")]
    out = paired_bootstrap_cer(a, b)
    assert out["n"] == 0 and out["delta_cer"] is None
