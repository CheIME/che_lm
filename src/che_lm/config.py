from dataclasses import dataclass


@dataclass
class CheLMConfig:
    """che-lm V1 极速基线规格契约（4 层 H=256，定长 64 锚点布局）"""

    # 词表与特殊 Token ID
    vocab_size: int = 9000
    pad_id: int = 0
    unk_id: int = 1
    sep_id: int = 2
    eng_id: int = 3
    num_id: int = 4

    # 64 位固定锚点布局：0..46 上文(47) + 47 [SEP](1) + 48..63 拼音(16)
    seq_len: int = 64
    max_ctx_len: int = 47
    sep_pos: int = 47
    max_py_len: int = 16

    # Transformer 主干维度 (V1)
    hidden_size: int = 256
    num_layers: int = 4
    num_heads: int = 4
    ffn_size: int = 1024  # 4 * hidden_size
    dropout: float = 0.1

    # 加性 Mask 屏蔽值：FP16 上限为 ±65504，-1e4 既不会溢出又能让 exp(x) 归零
    mask_value: float = -10000.0

    def __post_init__(self) -> None:
        assert self.max_ctx_len + 1 + self.max_py_len == self.seq_len
        assert self.sep_pos == self.max_ctx_len
        assert self.hidden_size % self.num_heads == 0

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads
