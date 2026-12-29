"""che_lm 评测子包：Rime / 自研模型 的整句输入基准测试。"""

from .metrics import (
    SentenceResult,
    levenshtein,
    normalize,
    paired_bootstrap_cer,
    score,
    wilson_ci,
)

__all__ = [
    "SentenceResult",
    "levenshtein",
    "normalize",
    "paired_bootstrap_cer",
    "score",
    "wilson_ci",
]
