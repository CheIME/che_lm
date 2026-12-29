"""评测指标：编辑距离、CER、SER、置信区间。

口径（与 README 保持一致）：
- CER（字错率，汇总）= Σ 编辑距离 / Σ 金句字数；可 > 1。
- CER（逐句平均）= mean_i(编辑距离_i / 金句字数_i)，单列，不与汇总口径混用。
- SER（句错率）= 预测与金句不完全一致的句数 / 总句数；top-1 口径。
- 归一化：其它→其他、他/她/它→他、的/地/得→的。strict 模式关闭。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from opencc import OpenCC

_CHAR_GROUPS: tuple[tuple[str, ...], ...] = (("他", "她", "它"), ("的", "地", "得"))
_PHRASES: tuple[tuple[str, str], ...] = (("其它", "其他"),)
_NORMALIZE_TABLE = str.maketrans({ch: group[0] for group in _CHAR_GROUPS for ch in group})

_T2S = OpenCC("t2s")


def normalize(s: str, strict: bool = False) -> str:
    """去首尾空白；非 strict 时做同义词归一化。"""
    t = s.strip()
    if strict:
        return t
    for a, b in _PHRASES:
        t = t.replace(a, b)
    return t.translate(_NORMALIZE_TABLE)


def is_traditional(text: str) -> bool:
    """t2s 转换后与原文不同即视为繁体句（字符级，长度不变）。"""
    converted = _T2S.convert(text)
    return len(converted) == len(text) and converted != text


def levenshtein(a: str, b: str) -> int:
    """经典 O(len(a)*len(b)) DP；句长规模足够。"""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            ins = cur[j - 1] + 1
            dele = prev[j] + 1
            sub = prev[j - 1] + (0 if ca == cb else 1)
            cur.append(min(ins, dele, sub))
        prev = cur
    return prev[-1]


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 置信区间，返回 (low, high)。n=0 返回 (0, 0)。"""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class SentenceResult:
    case_id: str
    domain: str
    gold: str
    pred: str
    ok: bool
    reason: str = ""
    latency_ms: float | None = None


@dataclass
class _Acc:
    n: int = 0
    correct: int = 0
    edits: int = 0
    chars: int = 0
    per_cer_sum: float = 0.0


def _pack(a: _Acc) -> dict:
    lo, hi = wilson_ci(a.correct, a.n)
    return {
        "n": a.n,
        "correct": a.correct,
        "ser": 1.0 - a.correct / a.n if a.n else None,
        "ser_ci95": [lo, hi],
        "cer": a.edits / a.chars if a.chars else None,
        "cer_mean_of_sentences": a.per_cer_sum / a.n if a.n else None,
        "edits": a.edits,
        "chars": a.chars,
    }


def score(results: list[SentenceResult], strict: bool = False) -> dict:
    """计算汇总指标，输出 overall 与 by_domain。"""
    f = (lambda s: s) if strict else normalize
    total = _Acc()
    by_domain: dict[str, _Acc] = {}

    for r in results:
        g = f(r.gold)
        p = f(r.pred) if r.ok else ""
        d = levenshtein(p, g)
        for acc in (total, by_domain.setdefault(r.domain, _Acc())):
            acc.n += 1
            acc.correct += int(g == p)
            acc.edits += d
            acc.chars += len(g)
            acc.per_cer_sum += d / len(g) if g else 0.0

    return {
        "strict": strict,
        "overall": _pack(total),
        "by_domain": {k: _pack(v) for k, v in sorted(by_domain.items())},
    }


def paired_bootstrap_cer(
    results_a: list[SentenceResult],
    results_b: list[SentenceResult],
    *,
    n_boot: int = 2000,
    seed: int = 2026,
    strict: bool = False,
) -> dict:
    """配对 bootstrap：两组结果按 case_id 对齐，估计 ΔCER = CER_a − CER_b 的 95% CI。"""
    f = (lambda s: s) if strict else normalize
    b_by_id = {r.case_id: r for r in results_b}
    pairs = []
    for ra in results_a:
        rb = b_by_id.get(ra.case_id)
        if rb is None:
            continue
        g = f(ra.gold)
        da = levenshtein(f(ra.pred) if ra.ok else "", g)
        db = levenshtein(f(rb.pred) if rb.ok else "", g)
        pairs.append((da, db, len(g)))
    if not pairs:
        return {"n": 0, "delta_cer": None, "ci95": None}
    total_chars = sum(c for _, _, c in pairs)
    delta = sum(a - b for a, b, _ in pairs) / total_chars
    rng = random.Random(seed)
    samples = []
    n = len(pairs)
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        sa = sum(pairs[i][0] for i in idx)
        sb = sum(pairs[i][1] for i in idx)
        sc = sum(pairs[i][2] for i in idx)
        samples.append((sa - sb) / sc if sc else 0.0)
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[int(0.975 * n_boot) - 1]
    return {"n": n, "delta_cer": delta, "ci95": [lo, hi]}
