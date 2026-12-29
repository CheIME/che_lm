"""评测用例：从 Nova-eval TSV 构建冻结用例表。

Nova-eval（https://github.com/nova-ime/nova-eval）列：
    id / split / domain / sentence / zrm / pinyin / context
- sentence：纯汉字、≥5 字。
- pinyin：空格分隔的无调全拼，ü 写作 v（lv / nve）。
本模块只做"读入 + 过滤 + 拼输入串"，不改读音。

输入串两种形态：
- contiguous（默认）：去空格直接连写，即真人连续全拼。
- apostrophe：在 a/o/e 开头的音节前加 '（xi'an），避免歧义。
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .metrics import is_traditional

HANZI_RE = set(chr(c) for c in range(0x4E00, 0x9FFF + 1))
_MIN_LEN = 5
_AOE = set("aoe")


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    domain: str
    sentence: str
    syllables: list[str]
    context: str
    source: str = "nova-eval"

    @property
    def n_chars(self) -> int:
        return len(self.sentence)

    def input_string(self, sep: str = "contiguous") -> str:
        """生成 Rime 输入串。sep: contiguous | apostrophe。"""
        syls = self.syllables
        if sep == "contiguous":
            return "".join(syls)
        if sep == "apostrophe":
            out: list[str] = []
            for i, s in enumerate(syls):
                if i > 0 and s and s[0] in _AOE:
                    out.append("'")
                out.append(s)
            return "".join(out)
        raise ValueError(f"unknown sep: {sep}")


def _is_pure_hanzi(s: str) -> bool:
    return bool(s) and all(ch in HANZI_RE for ch in s)


def _valid_syllable(s: str) -> bool:
    if not s or not s.isascii() or not s.isalpha():
        return False
    return any(v in s for v in "aoeiuv")


def load_nova_tsv(
    path: Path,
    *,
    drop_traditional: bool = True,
    min_len: int = _MIN_LEN,
) -> tuple[list[EvalCase], dict]:
    """读取 Nova-eval TSV，返回 (用例列表, 过滤统计)。"""
    cases: list[EvalCase] = []
    stats = {
        "total_rows": 0,
        "dropped_not_pure_hanzi": 0,
        "dropped_too_short": 0,
        "dropped_traditional": 0,
        "dropped_syllable_mismatch": 0,
        "dropped_bad_syllable": 0,
        "kept": 0,
    }
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        required = {"id", "domain", "sentence", "pinyin", "context"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"TSV missing columns: {sorted(missing)}")
        for row in reader:
            stats["total_rows"] += 1
            sent = (row["sentence"] or "").strip()
            if not _is_pure_hanzi(sent):
                stats["dropped_not_pure_hanzi"] += 1
                continue
            if len(sent) < min_len:
                stats["dropped_too_short"] += 1
                continue
            if drop_traditional and is_traditional(sent):
                stats["dropped_traditional"] += 1
                continue
            syls = (row["pinyin"] or "").split()
            if len(syls) != len(sent):
                stats["dropped_syllable_mismatch"] += 1
                continue
            if not all(_valid_syllable(s) for s in syls):
                stats["dropped_bad_syllable"] += 1
                continue
            cases.append(
                EvalCase(
                    case_id=row["id"],
                    domain=row["domain"],
                    sentence=sent,
                    syllables=syls,
                    context=(row["context"] or "").strip(),
                )
            )
            stats["kept"] += 1
    return cases, stats


def sample_smoke(cases: list[EvalCase], n: int = 100, seed: int = 2026) -> list[EvalCase]:
    """按领域分层、固定 seed 抽 smoke 子集。"""
    by_domain: dict[str, list[EvalCase]] = {}
    for c in cases:
        by_domain.setdefault(c.domain, []).append(c)
    domains = sorted(by_domain)
    per = max(1, n // len(domains))
    out: list[EvalCase] = []
    for d in domains:
        pool = by_domain[d]
        # 稳定抽样：按 case_id 排序后等距取
        pool = sorted(pool, key=lambda c: int(c.case_id))
        step = max(1, len(pool) / per)
        for i in range(per):
            idx = int(i * step) % len(pool)
            out.append(pool[idx])
    seen: set[str] = set()
    dedup = [c for c in out if not (c.case_id in seen or seen.add(c.case_id))]
    return dedup[:n]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_cases(cases: list[EvalCase], out_path: Path, meta: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": meta,
        "cases": [asdict(c) for c in cases],
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def load_cases(path: Path) -> tuple[list[EvalCase], dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase(**c) for c in payload["cases"]], payload.get("meta", {})
