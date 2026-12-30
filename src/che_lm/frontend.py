from collections.abc import Mapping, Sequence
import torch
import torch.nn as nn

from che_lm.config import CheLMConfig


class FixedAnchorPacker:
    def __init__(self, cfg: CheLMConfig, token_to_id: Mapping[str, int]) -> None:
        self.cfg = cfg
        self.token_to_id = token_to_id

    def pack_one(
        self, context_chars: Sequence[str], pinyin_syllables: Sequence[str]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        unk = cfg.unk_id

        ctx_ids = [self.token_to_id.get(c, unk) for c in context_chars][
            -cfg.max_ctx_len :
        ]
        py_ids = [self.token_to_id.get(p, unk) for p in pinyin_syllables][
            0 : cfg.max_py_len
        ]

        input_ids = [cfg.pad_id] * cfg.seq_len

        # fill context
        input_ids[cfg.max_ctx_len - len(ctx_ids) : cfg.max_ctx_len] = ctx_ids
        input_ids[cfg.sep_pos] = cfg.sep_id

        input_ids[cfg.sep_pos + 1 : cfg.sep_pos + 1 + len(py_ids)] = py_ids

        attn_mask = [0.0 if tid != cfg.pad_id else cfg.mask_value for tid in input_ids]

        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(attn_mask, dtype=torch.float32).view(1, 1, cfg.seq_len),
        )

    def pack_batch(
        self,
        samples: Sequence[tuple[Sequence[str], Sequence[str]]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ids_list, mask_list = zip(*(self.pack_one(ctx, py) for ctx, py in samples))
        return torch.stack(ids_list, dim=0), torch.stack(mask_list, dim=0)

class InputEmbedder(nn.Module):
    def __init__(self, cfg: CheLMConfig) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.hidden_size, padding_idx=cfg.pad_id)
        self.pos_emb = nn.Embedding(cfg.seq_len, cfg.hidden_size)
        self.seg_emb = nn.Embedding(2, cfg.hidden_size)
        self.norm = nn.LayerNorm(cfg.hidden_size)

        self.register_buffer("pos_ids", torch.arange(cfg.seq_len, dtype=torch.long), persistent=False)
        seg_ids = torch.zeros(cfg.seq_len, dtype=torch.long)
        seg_ids[cfg.sep_pos + 1 :] = 1
        self.register_buffer("seg_ids", seg_ids, persistent=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # [B, 96, H] + [96, H] + [96, H] -> 广播相加得到 [B, 96, H]
        x = self.tok_emb(input_ids) + self.pos_emb(self.pos_ids) + self.seg_emb(self.seg_ids)
        return self.norm(x)
