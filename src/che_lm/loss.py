import torch
import torch.nn as nn
import torch.nn.functional as F

from che_lm.dataset import IGNORE_ID
from che_lm.vocab import Vocab


class CheLMLoss(nn.Module):
    """
    同音字主损失 + 全词表辅助正则。
    同时提供 apply_homophone_mask() 给验证与推理直接复用，保证训练/推理约束严格一致。
    """

    syl_to_row: torch.Tensor
    homo_allowed: torch.Tensor

    def __init__(
        self,
        vocab: Vocab,
        aux_weight: float = 0.15,
        ignore_index: int = IGNORE_ID,
        mask_value: float = -10000.0,
    ) -> None:
        super().__init__()
        self.aux_weight: float = aux_weight
        self.ignore_index: int = ignore_index
        self.mask_value: float = mask_value

        vocab_size = len(vocab)
        num_syls = len(vocab.syl_to_char_ids)

        # 第 0 行留作空行占位；真正有效的音节映射到 1..num_syls
        syl_to_row = torch.zeros(vocab_size, dtype=torch.long)
        homo_allowed = torch.zeros((num_syls + 1, vocab_size), dtype=torch.bool)

        for row_idx, (syl_id, char_ids) in enumerate(vocab.syl_to_char_ids.items(), start=1):
            syl_to_row[syl_id] = row_idx
            homo_allowed[row_idx, char_ids] = True

        self.register_buffer("syl_to_row", syl_to_row, persistent=False)
        self.register_buffer("homo_allowed", homo_allowed, persistent=False)

    def apply_homophone_mask(self, logits: torch.Tensor, py_ids: torch.Tensor) -> torch.Tensor:
        """
        支持 [N, V] + [N]（训练有效槽位）或 [B, 16, V] + [B, 16]（推理/验证）。
        把非同音字位置打分压为 -10000.0，数学上 100% 屏蔽非同音字。
        """
        rows = self.syl_to_row[py_ids]
        allowed = self.homo_allowed[rows]
        return logits.masked_fill(~allowed, self.mask_value)

    def forward(
        self,
        logits: torch.Tensor,
        py_ids: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # logits: [B, 16, V], py_ids: [B, 16], labels: [B, 16]
        valid = labels != self.ignore_index

        # 强制升回 FP32 算 Softmax / CrossEntropy，开 BF16 混合精度训练时数值最稳
        v_logits = logits[valid].float()  # [N_valid, V]
        v_py = py_ids[valid]  # [N_valid]
        v_labels = labels[valid]  # [N_valid]

        homo_logits = self.apply_homophone_mask(v_logits, v_py)

        loss_homo = F.cross_entropy(homo_logits, v_labels)
        loss_full = F.cross_entropy(v_logits, v_labels)
        total_loss = loss_homo + self.aux_weight * loss_full

        # 返回 detach 张量而非 .item()，避免每步强制同步 GPU 拖慢吞吐
        return total_loss, loss_homo.detach(), loss_full.detach()

    def forward_hidden(
        self,
        py_hidden: torch.Tensor,
        py_ids: torch.Tensor,
        labels: torch.Tensor,
        lm_head: nn.Linear,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """与 forward 数学等价，但先按有效槽位 gather 主干输出再过 lm_head。

        py_hidden: [B, py, H]；平均只有少数槽位有效，这样 logits 从 [B, py, V] 缩到 [N_valid, V]，
        算量和 fp32 转换都省下来。lm_head 必须是模型自己的输出头（weight tying 下梯度照常回传）。"""
        valid = labels != self.ignore_index
        v_hidden = py_hidden[valid]  # [N_valid, H]
        v_py = py_ids[valid]
        v_labels = labels[valid]

        v_logits = lm_head(v_hidden).float()  # [N_valid, V]
        homo_logits = self.apply_homophone_mask(v_logits, v_py)

        loss_homo = F.cross_entropy(homo_logits, v_labels)
        loss_full = F.cross_entropy(v_logits, v_labels)
        total_loss = loss_homo + self.aux_weight * loss_full
        return total_loss, loss_homo.detach(), loss_full.detach()
