"""把 artifacts/<run>/ 的结果渲染成中文 Markdown 报告，可多组并排对比（准确率 + 性能）。

用法（仓库根目录）：
    uv run python scripts/eval/make_report.py \
        --run evals/rime/artifacts/full_contiguous=rime_frost \
        --run evals/zhiyi/artifacts/all_cpu/feather_cpu=feather_cpu \
        --run evals/zhiyi/artifacts/engine_1222_cpu=engine_1222_cpu \
        --out reports/ime_eval_v1/report.md --compare

每个 --run 是 `<artifacts 子目录>[=标签]`；报告从各目录读 summary.json / run_meta.json / predictions.jsonl。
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


def _load_run(spec: str) -> dict:
    path_str, _, label = spec.partition("=")
    d = Path(path_str)
    name = label or d.name
    return {
        "name": name,
        "dir": d,
        "summary": json.loads((d / "summary.json").read_text(encoding="utf-8")),
        "meta": json.loads((d / "run_meta.json").read_text(encoding="utf-8")),
        "preds": load_predictions(d / "predictions.jsonl"),
    }


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{x * 100:.2f}%"


def _ms(x: float | None) -> str:
    return "—" if x is None else f"{x:.1f}"


def _ci(ci: list[float]) -> str:
    return f"±{(ci[1] - ci[0]) * 50:.1f}"


def _backend_label(r: dict) -> str:
    b = r["meta"]["backend"]
    parts = [b.get("name", "?")]
    for k in ("model", "graph", "device"):
        if b.get(k):
            parts.append(str(b[k]))
    return " / ".join(parts)


def _overall_table(runs: list[dict]) -> list[str]:
    lines = [
        "| 运行 | 后端 | 句数 | 整句正确 | SER（归一化） | SER（严格） | CER（归一化） | CER（严格） | 逐句 CER |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        n = r["summary"]["normalized"]["overall"]
        s = r["summary"]["strict"]["overall"]
        lines.append(
            f"| `{r['name']}` | {_backend_label(r)} | {n['n']} | {n['correct']} | "
            f"{_pct(n['ser'])} {_ci(n['ser_ci95'])} | {_pct(s['ser'])} | {_pct(n['cer'])} | "
            f"{_pct(s['cer'])} | {_pct(n['cer_mean_of_sentences'])} |"
        )
    return lines


def _latency_table(runs: list[dict]) -> list[str]:
    lines = [
        "| 运行 | 设备 | 均值 ms | p50 | p95 | p99 | 吞吐 句/s | 加载 ms | 墙钟 s | 峰值 RSS MB |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in runs:
        lat = r["summary"].get("latency") or {}
        mem = r["summary"].get("memory") or {}
        dev = r["meta"]["backend"].get("device", "—")
        lines.append(
            f"| `{r['name']}` | {dev} | {_ms(lat.get('mean_ms'))} | {_ms(lat.get('p50_ms'))} | "
            f"{_ms(lat.get('p95_ms'))} | {_ms(lat.get('p99_ms'))} | {lat.get('throughput_sps') or '—'} | "
            f"{_ms(mem.get('load_ms'))} | {r['summary'].get('wall_clock_s', '—')} | {_ms(mem.get('peak_wset_mb'))} |"
        )
    return lines


def _latency_by_len_table(runs: list[dict]) -> list[str]:
    labels = ["<=8", "9-14", ">=15"]
    header = "| 句长 | " + " | ".join(f"{r['name']} n/p50/p95" for r in runs) + " |"
    lines = [header, "|---|" + "---|" * len(runs)]
    for lab in labels:
        cells = []
        for r in runs:
            b = (r["summary"].get("latency") or {}).get("by_len", {}).get(lab) or {}
            cells.append(f"{b.get('n', 0)} / {_ms(b.get('p50_ms'))} / {_ms(b.get('p95_ms'))}")
        lines.append(f"| {lab} 字 | " + " | ".join(cells) + " |")
    return lines


def _domain_table(runs: list[dict]) -> list[str]:
    domains = sorted({d for r in runs for d in r["summary"]["normalized"]["by_domain"]})
    header = "| 领域 | " + " | ".join(f"{r['name']} SER/CER" for r in runs) + " |"
    lines = [header, "|---|" + "---|" * len(runs)]
    for d in domains:
        cells = []
        for r in runs:
            b = r["summary"]["normalized"]["by_domain"].get(d)
            cells.append("—" if not b else f"{_pct(b['ser'])} / {_pct(b['cer'])}")
        lines.append(f"| {d} | " + " | ".join(cells) + " |")
    return lines


def _env_table(runs: list[dict]) -> list[str]:
    lines = [
        "| 运行 | 平台 | CPU | RAM GB | GPU | ORT | ORT providers | Python |",
        "|---|---|---|---:|---|---|---|---|",
    ]
    for r in runs:
        e = r["meta"].get("environment") or {}
        lines.append(
            f"| `{r['name']}` | {e.get('platform', '?')} | {e.get('cpu_count_physical', '?')}C/{e.get('cpu_count_logical', '?')}T | "
            f"{e.get('ram_total_gb', '?')} | {e.get('gpu') or '—'} | {e.get('onnxruntime') or '—'} | "
            f"{','.join(e.get('ort_providers') or []) or '—'} | {e.get('python', '?')} |"
        )
    return lines


def _params_table(runs: list[dict]) -> list[str]:
    lines = ["| 运行 | 后端版本 | 模型 / 图 | 参数 | 失败 |", "|---|---|---|---|---|"]
    for r in runs:
        b = r["meta"]["backend"]
        p = r["meta"].get("params") or {}
        f = r["summary"]["failures"]
        pstr = ", ".join(f"{k}={v}" for k, v in p.items() if v not in (None, "", False))
        lines.append(
            f"| `{r['name']}` | {b.get('version', b.get('onnxruntime', '?'))} | "
            f"{b.get('model', b.get('schema_id', '?'))} / {b.get('graph', '?')} | {pstr} | "
            f"{f['count']}{(' ' + str(f['reasons'])) if f['reasons'] else ''} |"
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


def _error_examples(runs: list[dict], k: int = 10) -> list[str]:
    lines = []
    for r in runs:
        wrong = [p for p in r["preds"] if not p.ok or p.pred != p.gold]
        lines.append(f"#### `{r['name']}` 错句示例（{len(wrong)} 句错，列前 {k}）")
        lines.append("")
        lines.append("| gold | pred | 距离 |")
        lines.append("|---|---|---:|")
        for p in wrong[:k]:
            lines.append(f"| {p.gold} | {p.pred or '（空）'} | {levenshtein(p.pred, p.gold)} |")
        lines.append("")
    return lines


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Markdown report from evaluation runs")
    ap.add_argument("--run", action="append", required=True, help="<artifacts dir>[=label]，可重复")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--compare", action="store_true", help="附上配对 bootstrap 与错句示例")
    ap.add_argument("--title", default="输入法整句评测报告")
    args = ap.parse_args()

    runs = [_load_run(s) for s in args.run]
    m0 = runs[0]["meta"]
    c0 = m0.get("cases") or {}

    out: list[str] = []
    out.append(f"# {args.title}")
    out.append("")
    out.append(f"- 生成时间：{datetime.now(UTC).astimezone().isoformat(timespec='seconds')}")
    if c0:
        out.append(
            f"- 用例：{c0.get('source', '?')}，TSV sha256 `{str(c0.get('tsv_sha256', '?'))[:16]}…`，"
            f"过滤后 {c0.get('filters', {}).get('kept', '?')} 句 / {c0.get('n_domains', '?')} 领域"
        )
    out.append("")
    out.append("## 总体")
    out.append("")
    out.extend(_overall_table(runs))
    out.append("")
    out.append("## 性能")
    out.append("")
    out.extend(_latency_table(runs))
    out.append("")
    out.append("### 按句长分桶的延迟（n / p50 ms / p95 ms）")
    out.append("")
    out.extend(_latency_by_len_table(runs))
    out.append("")
    out.append("## 运行参数")
    out.append("")
    out.extend(_params_table(runs))
    out.append("")
    out.append("## 评测环境")
    out.append("")
    out.extend(_env_table(runs))
    out.append("")
    out.append("## 分领域（归一化 SER / CER）")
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
    out.append("- 每句独立会话、无上文、无用户词库，逐句确定性。")
    out.append(
        "- 延迟 = 每句从喂输入到拿到 top-1 的墙钟时间，含束搜/重排的宿主侧开销，不含模型加载；"
        "各运行在各自空闲时段单独跑，不与其它评测并行。"
    )
    out.append("")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(out), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
