from che_lm.config import CheLMConfig
from che_lm.frontend import FixedAnchorPacker


def test_v2_default_layout_is_96_slots() -> None:
    cfg = CheLMConfig()
    assert (cfg.seq_len, cfg.max_ctx_len, cfg.sep_pos, cfg.max_py_len) == (96, 63, 63, 32)
    assert (cfg.num_layers, cfg.hidden_size, cfg.num_heads, cfg.ffn_size) == (6, 384, 6, 1536)


def test_packer_places_ctx_sep_and_pinyin_and_truncates() -> None:
    cfg = CheLMConfig()
    tokens = {
        c: 100 + i for i, c in enumerate("甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥天地人")
    }
    tokens.update({s: 500 + i for i, s in enumerate(["a", "b", "c", "d"])})
    tokens["sep"] = cfg.sep_id
    packer = FixedAnchorPacker(cfg, tokens)

    # 上文不足 63 字：右对齐紧贴 SEP，左边补 PAD
    ctx = list("戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥") + list("甲乙丙丁")
    py = ["a", "b", "c"]
    ids, mask = packer.pack_one(ctx, py)
    assert ids.shape == (96,) and mask.shape == (1, 1, 96)
    assert int(ids[cfg.sep_pos]) == cfg.sep_id
    assert ids[: cfg.max_ctx_len - 22].tolist() == [cfg.pad_id] * (cfg.max_ctx_len - 22)
    assert ids[cfg.max_ctx_len - 22 : cfg.sep_pos].tolist() == [tokens[c] for c in ctx]
    assert ids[cfg.max_ctx_len - 4 : cfg.max_ctx_len].tolist() == [tokens[c] for c in "甲乙丙丁"]
    assert ids[cfg.sep_pos + 1 : cfg.sep_pos + 4].tolist() == [500, 501, 502]
    assert ids[cfg.sep_pos + 4 :].tolist() == [cfg.pad_id] * 29
    # 左侧 PAD 屏蔽，其余可见
    assert float(mask[0, 0, 0]) == cfg.mask_value and float(mask[0, 0, cfg.max_ctx_len - 1]) == 0.0
    assert float(mask[0, 0, 63]) == 0.0
    assert float(mask[0, 0, 64]) == 0.0 and float(mask[0, 0, 95]) == cfg.mask_value

    # 上文超过 63 字：只保留最后 63 个，左边不留 PAD
    long_ctx = list("天地人" * 25) + list("甲乙丙丁")
    ids2, _ = packer.pack_one(long_ctx, py)
    assert ids2[: cfg.max_ctx_len].tolist() == [tokens[c] for c in long_ctx[-63:]]
    assert int(ids2[cfg.max_ctx_len]) == cfg.sep_id
    assert int(ids2[cfg.max_ctx_len - 1]) == tokens["丁"]


def test_packer_truncates_pinyin_to_32() -> None:
    cfg = CheLMConfig()
    tokens = {"s": 500, **{f"p{i}": 600 + i for i in range(40)}}
    ids, _ = FixedAnchorPacker(cfg, tokens).pack_one([], [f"p{i}" for i in range(40)])
    assert ids[cfg.sep_pos + 1 :].tolist() == [600 + i for i in range(32)]
    assert int((ids == cfg.sep_id).nonzero()[0]) == 63
