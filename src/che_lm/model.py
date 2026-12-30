import math

import torch
import torch.nn as nn

from che_lm.config import CheLMConfig
from che_lm.frontend import InputEmbedder


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, cfg: CheLMConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads  # 6
        self.head_dim = cfg.head_dim  # 64
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # 分别投影出 Q、K、V（各 384 -> 384）
        self.q_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.out_proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden = x.shape  # [B, 96, 384]

        # 1. 线性投影并拆成多头: [B, 96, 384] -> [B, 96, 6, 64] -> [B, 6, 96, 64]
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 2. 两两算内积并缩放: [B, 6, 96, 64] @ [B, 6, 64, 96] -> [B, 6, 96, 96]
        # scores[b, h, i, j] 表示第 i 个槽位对第 j 个槽位的关注原始分
        scores = (q @ k.transpose(-2, -1)) * self.scale

        # 3. 叠加 Mask 并归一化: [B, 6, 96, 96] + [B, 1, 1, 96]
        scores = scores + attn_mask
        weights = torch.softmax(scores, dim=-1)
        weights = self.dropout(weights)

        # 4. 用注意力权重对 V 加权求和: [B, 6, 96, 96] @ [B, 6, 96, 64] -> [B, 6, 96, 64]
        out = weights @ v

        # 5. 拼回 6 个头: [B, 6, 96, 64] -> [B, 96, 6, 64] -> [B, 96, 384]
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, hidden)
        return self.out_proj(out)


class FeedForward(nn.Module):
    """逐位置前馈网络：对每个槽位的 384 维向量独立做非线性特征变换"""

    def __init__(self, cfg: CheLMConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_size, cfg.ffn_size)  # 384 -> 1536
        self.act = nn.GELU()
        self.fc2 = nn.Linear(cfg.ffn_size, cfg.hidden_size)  # 1536 -> 384
        self.dropout = nn.Dropout(cfg.dropout)  # 随机丢掉一些权重，缓解过拟合

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.dropout(self.act(self.fc1(x))))


class EncoderLayer(nn.Module):
    """单层 Pre-LN Transformer Encoder Block"""

    def __init__(self, cfg: CheLMConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_size)
        self.attn = MultiHeadSelfAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.hidden_size)
        self.ffn = FeedForward(cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # 子层 1：跨位置信息汇总（Attention）+ 残差
        x = x + self.dropout(self.attn(self.norm1(x), attn_mask))
        # 子层 2：逐位置非线性加工（FFN）+ 残差
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x


class EncoderBackbone(nn.Module):
    """纯静态主干（后续导出 ONNX 跑 NPU 的就是这一整块）"""

    def __init__(self, cfg: CheLMConfig) -> None:
        super().__init__()
        self.py_start = cfg.sep_pos + 1  # 64
        self.layers = nn.ModuleList([EncoderLayer(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = nn.LayerNorm(cfg.hidden_size)

    def forward(self, inputs_embeds: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = inputs_embeds  # [B, 96, 384]
        for layer in self.layers:
            x = layer(x, attn_mask)
        x = self.final_norm(x)
        # 静态切片：只留最后 32 个拼音槽位 -> [B, 32, 384]
        return x[:, self.py_start :, :]


class CheLM(nn.Module):
    """完整端到端模型（训练期用）：输入 ID -> 输出词表打分"""

    def __init__(self, cfg: CheLMConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embedder = InputEmbedder(cfg)
        self.backbone = EncoderBackbone(cfg)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

        # Weight Tying：输出头与输入 Embedding 共享同一块 [V, 384] 权重内存
        self.lm_head.weight = self.embedder.tok_emb.weight
        nn.init.normal_(self.embedder.tok_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.embedder.tok_emb.weight[cfg.pad_id].zero_()

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        embeds = self.embedder(input_ids)  # [B, 96, 384]
        py_hidden = self.backbone(embeds, attn_mask)  # [B, 32, 384]
        return self.lm_head(py_hidden)  # [B, 32, V]

    def forward_hidden(self, input_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """只到主干输出 [B, max_py_len, H]；训练时配合 CheLMLoss.forward_hidden 只对有效拼音槽位
        过 lm_head，避免对整段 PAD 槽位算 [B, py, V] 大矩阵。"""
        return self.backbone(self.embedder(input_ids), attn_mask)


if __name__ == "__main__":
    cfg = CheLMConfig()
    from che_lm.frontend import FixedAnchorPacker, InputEmbedder

    packer = FixedAnchorPacker(cfg, {"a": 10})

    mhsa = MultiHeadSelfAttention(cfg)
    inemb = InputEmbedder(cfg)

    ids, masks = packer.pack_batch([("aaaaaaaaaaaaaaaaaa", "aaaaaaaaaa")])
    embs = inemb.forward(ids)
    out = mhsa.forward(embs, masks)

    print(
        f"Out Shape: {out.shape}\nIds Shape: {ids.shape}\nMasks Shape: {masks.shape}\nEmbedding Shape: {embs.shape}"
    )

    model = CheLM(cfg)
    logits = model(ids, masks)
    total_params = sum(p.numel() for p in model.parameters())
    print("Logits Shape:", logits.shape)
    print(f"Total Params: {total_params:,} ({total_params / 1e6:.2f}M)")
