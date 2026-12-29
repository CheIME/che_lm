from __future__ import annotations

import json
from pathlib import Path


class Vocab:
    """统一词表与同音字映射（训练、数据预处理、推理共用这一份契约）"""

    def __init__(
        self,
        tokens: list[str],
        syl_to_chars: dict[str, list[int]],
    ) -> None:
        self.id_to_token: list[str] = tokens
        self.token_to_id: dict[str, int] = {tok: i for i, tok in enumerate(tokens)}

        # 用音节 ID 做键，方便训练时直接拿 tensor 索引查同音字集合
        self.syl_to_char_ids: dict[int, list[int]] = {
            self.token_to_id[syl]: char_ids
            for syl, char_ids in syl_to_chars.items()
            if syl in self.token_to_id
        }

    def __len__(self) -> int:
        return len(self.id_to_token)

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
            self.id_to_token[syl_id]: char_ids
            for syl_id, char_ids in self.syl_to_char_ids.items()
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
