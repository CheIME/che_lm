"""评测后端协议：输入用例 → 逐句预测结果。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ..datasets import EvalCase
from ..metrics import SentenceResult


@dataclass(frozen=True)
class BackendInfo:
    """后端身份信息，写进报告用于复现。"""

    name: str
    version: str = ""
    detail: dict | None = None


class Backend:
    """所有后端实现此协议。实现方负责每句的输入隔离与状态清理。"""

    name: str = "base"

    def info(self) -> BackendInfo:
        return BackendInfo(name=self.name)

    def predict(self, cases: Sequence[EvalCase]) -> list[SentenceResult]:
        raise NotImplementedError

    def predict_one(self, case: EvalCase) -> SentenceResult:
        """单句预测；实现方应保证句间状态隔离。"""
        raise NotImplementedError

    def close(self) -> None:  # noqa: B027 - 默认无资源需释放
        pass
