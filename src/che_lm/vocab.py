from __future__ import annotations

import json
import re
from pathlib import Path

# 汉字 Unicode 区块：基本区、扩展 A、兼容区、扩展 B–F（通用规范汉字表三级字最大到 U+2CE93）
HANZI_RANGES: tuple[tuple[int, int], ...] = (
    (0x4E00, 0x9FFF),
    (0x3400, 0x4DBF),
    (0xF900, 0xFAFF),
    (0x20000, 0x2FFFF),
)
HANZI_CLASS = "".join(
    f"\\u{lo:04x}-\\u{hi:04x}" if hi <= 0xFFFF else f"\\U{lo:08x}-\\U{hi:08x}"
    for lo, hi in HANZI_RANGES
)
HANZI_RE = re.compile(f"[{HANZI_CLASS}]")


def is_hanzi(ch: str) -> bool:
    """单字是否为汉字（含扩展 A / 兼容 / 扩展 B–F），训练、注音、编码、词表共用这一口径。"""
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return any(lo <= cp <= hi for lo, hi in HANZI_RANGES)


class Vocab:
    """统一词表与同音字映射（训练、数据预处理、推理共用这一份契约）"""

    def __init__(
        self,
        tokens: list[str],
        syl_to_chars: dict[str, list[int]],
    ) -> None:
        self.id_to_token: list[str] = tokens
        self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(tokens)}
        self._reading_less: set[str] | None = None

        # 用音节 ID 做键，方便训练时直接拿 tensor 索引查同音字集合
        self.syl_to_char_ids: dict[int, list[int]] = {
            self.token_to_id[syl]: char_ids
            for syl, char_ids in syl_to_chars.items()
            if syl in self.token_to_id
        }

    def __len__(self) -> int:
        return len(self.id_to_token)

    @property
    def reading_less_hanzi(self) -> set[str]:
        """词表里没有任何读音的汉字（如兼容区异体字）：不能被预测，含它们的语段应在注音/编码阶段丢弃。"""
        if self._reading_less is None:
            with_reading = set()
            for char_ids in self.syl_to_char_ids.values():
                with_reading.update(char_ids)
            self._reading_less = {
                tok
                for tok, tid in self.token_to_id.items()
                if is_hanzi(tok) and tid not in with_reading
            }
        return self._reading_less

    def encode(self, token: str, unk_id: int = 1) -> int:
        return self.token_to_id.get(token, unk_id)

    def decode(self, token_id: int) -> str:
        return self.id_to_token[token_id]

    def homophones(self, syl: str | int) -> list[int]:
        syl_id = self.token_to_id[syl] if isinstance(syl, str) else syl
        return self.syl_to_char_ids.get(syl_id, [])

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # 存盘时用可读的音节字符串做键，方便人眼打开检查
        syl_to_chars_str = {
            self.id_to_token[syl_id]: char_ids for syl_id, char_ids in self.syl_to_char_ids.items()
        }
        payload = {
            "tokens": self.id_to_token,
            "syl_to_chars": syl_to_chars_str,
        }
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Vocab:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            tokens=payload["tokens"],
            syl_to_chars=payload["syl_to_chars"],
        )
