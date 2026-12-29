"""把 artifacts/<run>/ 的结果渲染成中文 Markdown 报告，可多组并排对比。

用法（仓库根目录）：
    uv run python scripts/eval/make_report.py --runs smoke_setinput --out reports/rime_eval/smoke.md
    uv run python scripts/eval/make_report.py --runs full_contiguous full_apostrophe --compare
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from che_lm.eval.metrics import SentenceResult, levenshtein, paired_bootstrap_cer  # noqa: E402
from che_lm.eval.runner import load_predictions  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RT = ROOT / "evals" / "rime"


def _load_run(run: str, root: Path) -> dict:
    d = root / run
    return {
        "name": run,
        "summary": json.loads((d / "summary.json").read_text(encoding="utf-8")),
        "meta": json.loads((d / "run_meta.json").read_text(encoding="utf-8")),
        "preds": load_predictions(d / "predictions.jsonl"),
    }


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.2f}%"


def _ci(ci: list[float]) -> str:
    return f"±{(ci[1] - ci[0]) * 50:.1f}"


def _overall_table(runs: list[dict]) -> list[str]:
    lines = [
        "| 运行 | 句数 | 整句正确 | SER（归一化） | SER（严格） | CER（归一化） | CER（严格） | 逐句 CER |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        n = r["summary"]["normalized"]["overall"]
        s = r["summary"]["strict"]["overall"]
        lines.append(
            f"| `{r['name']}` | {n['n']} | {n['correct']} | {_pct(n['ser'])} {_ci(n['ser_ci95'])} | "
            f"{_pct(s['ser'])} | {_pct(n['cer'])} | {_pct(s['cer'])} | {_pct(n['cer_mean_of_sentences'])} |"
        )
    return lines


def _domain_table(runs: list[dict]) -> list[str]:
    domains = sorted({d for r in runs for d in r["summary"]["normalized"]["by_domain"]})
    header = "| 领域 | " + " | ".join(f"{r['name']} 句/SER/CER" for r in runs) + " |"
    sep = "|---|" + "---|" * len(runs)
    lines = [header, sep]
    for d in domains:
        cells = []
        for r in runs:
            b = r["summary"]["normalized"]["by_domain"].get(d)
            cells.append("—" if not b else f"{b['n']} / {_pct(b['ser'])} / {_pct(b['cer'])}")
        lines.append(f"| {d} | " + " | ".join(cells) + " |")
    return lines


def _params_table(runs: list[dict]) -> list[str]:
    lines = [
        "| 运行 | schema | 输入 | 取值 | 分隔 | librime | 用例 | 耗时 |",
        "|---|---|---|---|---|---|---|---:|",
    ]
    for r in runs:
        m = r["meta"]
        p = m["params"]
        b = m["backend"]
        cases = m["cases"]
        limit = cases.get("limit")
        case_label = Path(cases.get("tsv_path", "?")).name + (f" (limit {limit})" if limit else "")
        lines.append(
            f"| `{r['name']}` | {p['schema']} | {p['input_mode']} | {p['final']} | {p['sep']} | "
            f"{b.get('version', '?')} | {case_label} | "
            f"{m['elapsed_s']}s |"
        )
    return lines


def _failures_block(runs: list[dict]) -> list[str]:
    lines = []
    for r in runs:
        f = r["summary"]["failures"]
        lines.append(
            f"- `{r['name']}`：失败 {f['count']} 句"
            + (f"，原因 {f['reasons']}" if f["reasons"] else "")
        )
    return lines


def _compare_block(runs: list[dict]) -> list[str]:
    if len(runs) < 2:
        return []
    lines = ["### 配对差异（ΔCER = 前者 − 后者，负值表示前者更好）", ""]
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            a: list[SentenceResult] = runs[i]["preds"]
            b: list[SentenceResult] = runs[j]["preds"]
            out = paired_bootstrap_cer(a, b)
            if out["delta_cer"] is None:
                lines.append(f"- `{runs[i]['name']}` vs `{runs[j]['name']}`：无可配对句子")
                continue
            lo, hi = out["ci95"]
            sig = "显著" if (lo > 0 or hi < 0) else "不显著（CI 含 0）"
            lines.append(
                f"- `{runs[i]['name']}` vs `{runs[j]['name']}`：ΔCER = {out['delta_cer'] * 100:+.2f} 个百分点，"
                f"95% CI [{lo * 100:+.2f}, {hi * 100:+.2f}]，{sig}（n={out['n']}）"
            )
    return lines


def _error_examples(runs: list[dict], k: int = 12) -> list[str]:
    lines = []
    for r in runs:
        wrong = [p for p in r["preds"] if not p.ok or p.pred != p.gold]
        lines.append(f"#### `{r['name']}` 错句示例（{len(wrong)} 句错，列前 {k}）")
        lines.append("")
        lines.append("| gold | pred | 距离 |")
        lines.append("|---|---|---:|")
        for p in wrong[:k]:
            d = levenshtein(p.pred, p.gold)
            lines.append(f"| {p.gold} | {p.pred or '（空）'} | {d} |")
        lines.append("")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Markdown report from evaluation runs")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--artifacts-root", type=Path, default=RT / "artifacts")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compare", action="store_true", help="附上配对 bootstrap 与错句示例")
    args = ap.parse_args()

    runs = [_load_run(r, args.artifacts_root) for r in args.runs]
    m0 = runs[0]["meta"]
    b0 = m0["backend"]["detail"]

    out: list[str] = []
    out.append("# Rime 整句输入评测报告")
    out.append("")
    out.append(f"- 生成时间：{datetime.now(UTC).astimezone().isoformat(timespec='seconds')}")
    out.append(
        f"- 后端：librime {m0['backend'].get('version', '?')}（`{b0.get('rime_dll', '?')}`）"
    )
    out.append(f"- 方案：`{m0['params']['schema']}`（rime-frost 上游固定 commit，禁用用户词库）")
    out.append(
        f"- 用例：{m0['cases'].get('source', '?')}，TSV sha256 `{str(m0['cases'].get('tsv_sha256', '?'))[:16]}…`，"
        f"过滤后 {m0['cases'].get('filters', {}).get('kept', '?')} 句 / {m0['cases'].get('n_domains', '?')} 领域"
    )
    out.append("")
    out.append("## 总体")
    out.append("")
    out.extend(_overall_table(runs))
    out.append("")
    out.append("## 运行参数")
    out.append("")
    out.extend(_params_table(runs))
    out.append("")
    out.append("## 失败统计")
    out.append("")
    out.extend(_failures_block(runs))
    out.append("")
    out.append("## 分领域（归一化）")
    out.append("")
    out.extend(_domain_table(runs))
    out.append("")
    if args.compare:
        out.extend(_compare_block(runs))
        out.append("")
        out.append("## 错句示例")
        out.append("")
        out.extend(_error_examples(runs))
    out.append("## 口径说明")
    out.append("")
    out.append(
        "- **SER**（句错率）= 首选与金句不完全一致的句数 / 总句数；**CER** = Σ编辑距离 / Σ金句字数（可 > 1）。"
    )
    out.append("- 归一化：她/它→他、的/地/得→的、其它→其他；严格模式逐字比较。两套都报，不隐藏。")
    out.append(
        "- 输入串为 Nova-eval 自带全拼列去空格连写（`contiguous`）；`apostrophe` 在 a/o/e 开头音节前加 `'`。"
    )
    out.append("- 每句新建 librime 会话，无上文、无用户词库、逐句确定性。")
    out.append(
        "- 与社区 rime-schema-compare 的白霜分数**不可直接比**：语料、输入串生成、归一化规则都不同。"
    )
    out.append("")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
