from pathlib import Path

import torch

from che_lm.config import CheLMConfig
from che_lm.dataset import IGNORE_ID, LONG_END_MIN, PinyinDataset
from che_lm.loss import CheLMLoss
from che_lm.model import CheLM
from che_lm.vocab import Vocab

VOCAB = Vocab.load("data/vocab.json")


def _small_cfg() -> CheLMConfig:
    return CheLMConfig(
        vocab_size=len(VOCAB), num_layers=2, hidden_size=64, num_heads=4, ffn_size=128
    )


def test_forward_hidden_matches_full_logits_path() -> None:
    torch.manual_seed(0)
    cfg = _small_cfg()
    model = CheLM(cfg).eval()  # 关掉 dropout，两条路径才逐值可比
    criterion = CheLMLoss(VOCAB, aux_weight=0.15)
    B = 8
    ids = torch.full((B, cfg.seq_len), cfg.pad_id, dtype=torch.long)
    ids[:, :30] = torch.randint(100, cfg.vocab_size, (B, 30))  # 部分上文
    ids[:, cfg.sep_pos] = cfg.sep_id
    ids[:, cfg.sep_pos + 1 :] = torch.randint(100, cfg.vocab_size, (B, cfg.max_py_len))
    mask = torch.where(ids == cfg.pad_id, cfg.mask_value, 0.0).view(B, 1, 1, cfg.seq_len)
    labels = torch.full((B, cfg.max_py_len), IGNORE_ID, dtype=torch.long)
    for b in range(B):
        k = 1 + b % 6
        labels[b, :k] = torch.randint(100, cfg.vocab_size, (k,))
    py_ids = ids[:, cfg.sep_pos + 1 :]

    ref = criterion(model(ids, mask), py_ids, labels)
    got = criterion.forward_hidden(model.forward_hidden(ids, mask), py_ids, labels, model.lm_head)
    for r, g in zip(ref, got, strict=True):
        assert torch.allclose(r, g, atol=1e-5), (r, g)

    # 梯度能经 lm_head 回传到共享的词嵌入
    got[0].backward()
    assert model.lm_head.weight.grad is not None
    assert model.lm_head.weight.grad.abs().sum() > 0


def _write_synthetic_pt(path: Path, n_rows: int, source_id: int) -> None:
    char_id = VOCAB.token_to_id["一"]
    syl_id = VOCAB.token_to_id["yi"]
    run = 40
    chars, syls, flags, offsets = [], [], [], [0]
    for _ in range(n_rows):
        for k in range(run):
            f = 0
            if k % 2 == 0:
                f |= 1  # WORD_START
            if k % 2 == 1:
                f |= 2  # WORD_END
            if k == 0:
                f |= 4  # CLAUSE_START
            chars.append(char_id)
            syls.append(syl_id)
            flags.append(f)
        offsets.append(len(chars))
    torch.save(
        {
            "char_ids": torch.tensor(chars, dtype=torch.int16),
            "syl_ids": torch.tensor(syls, dtype=torch.int16),
            "flags": torch.tensor(flags, dtype=torch.uint8),
            "offsets": torch.tensor(offsets, dtype=torch.int64),
            "row_source": torch.full((n_rows,), source_id, dtype=torch.uint8),
            "row_doc": torch.arange(n_rows, dtype=torch.int64),
            "source_names": ["unknown", "synthetic"],
        },
        path,
    )


def test_dataset_long_end_bucket_and_source(tmp_path: Path) -> None:
    import random

    random.seed(1234)  # PinyinDataset 训练集走全局 random，固定种子避免受测试顺序影响
    pt = tmp_path / "syn.pt"
    _write_synthetic_pt(pt, 4, source_id=1)
    cfg = CheLMConfig(vocab_size=len(VOCAB))

    def long_share(ds: PinyinDataset) -> float:
        n_long = 0
        n = 0
        for i in range(len(ds)):
            _, _, labels, src = ds[i]
            m = int((labels != IGNORE_ID).sum())
            n += 1
            n_long += m >= LONG_END_MIN
            assert src.item() == 1  # 来源 id 从 .pt 带出来
        return n_long / n

    assert PinyinDataset(pt, cfg, VOCAB, is_train=False).source_names == ["unknown", "synthetic"]
    off = PinyinDataset(pt, cfg, VOCAB, is_train=True, long_end_prob=0.0)
    on = PinyinDataset(pt, cfg, VOCAB, is_train=True, long_end_prob=1.0)
    share_off = long_share(off)
    share_on = long_share(on)
    assert share_on > 0.6, f"long_end_prob=1 应大多数样本 >= {LONG_END_MIN} 字，实际 {share_on:.2f}"
    assert share_off < 0.3, f"long_end_prob=0 应很少长样本，实际 {share_off:.2f}"
