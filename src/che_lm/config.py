from dataclasses import dataclass


@dataclass
class CheLMConfig:
    """che-lm V2 规格契约（6 层 H=384，定长 96 锚点布局）

    布局：0..62 上文(63) + 63 [SEP](1) + 64..95 拼音(32)。
    V1 检查点（4L×256，64 = 47+1+16）由 cli_ime / export_npu / eval 从 ckpt["config"]
    重建配置，不依赖这里的默认值。
    """

    # 词表与特殊 Token ID
    vocab_size: int = 9000
    pad_id: int = 0
    unk_id: int = 1
    sep_id: int = 2
    eng_id: int = 3
    num_id: int = 4

    # 96 位固定锚点布局：0..62 上文(63) + 63 [SEP](1) + 64..95 拼音(32)
    seq_len: int = 96
    max_ctx_len: int = 63
    sep_pos: int = 63
    max_py_len: int = 32

    # Transformer 主干维度 (V2)
    hidden_size: int = 384
    num_layers: int = 6
    num_heads: int = 6
    ffn_size: int = 1536  # 4 * hidden_size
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
