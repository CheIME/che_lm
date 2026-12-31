"""生成 Nova G2PW benchmark 对比图（数据：chart_data.json，5,700 句，越低越好）。"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = json.loads((HERE / "chart_data.json").read_text(encoding="utf-8"))
OUT = HERE / "charts"
OUT.mkdir(exist_ok=True)

FONT = r"C:\Windows\Fonts\msyh.ttc"
font_manager.fontManager.addfont(FONT)
FONT_NAME = font_manager.FontProperties(fname=FONT).get_name()
plt.rcParams.update(
    {
        "font.family": FONT_NAME,
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": 9,
    }
)

COLORS = {"Rime": "#0072B2", "知意": "#009E73", "chelm": "#D55E00"}
SHORT_FAMILY = {"Rime": "Rime+万象", "知意": "知意", "chelm": "chelm E79"}


def clean_label(label: str) -> str:
    return (
        label.replace("知意 C++ 1222", "知意引擎 1222")
        .replace("知意 C++ 1225", "知意引擎 1225")
        .replace("（上界）", "（诊断上界）")
    )


# ---------------- Figure 1: new benchmark, SER + CER ----------------
rows = sorted(DATA, key=lambda r: r["new"]["ser"])
fig, axes = plt.subplots(1, 2, figsize=(13.2, 7.4), sharey=True)
ys = list(range(len(rows)))
handles = [Patch(facecolor=COLORS[k], label=SHORT_FAMILY[k]) for k in ("Rime", "知意", "chelm")]
for ax, key, title in (
    (axes[0], "ser", "句错率 SER（越低越好）"),
    (axes[1], "cer", "字错率 CER（越低越好）"),
):
    vals = [r["new"][key] for r in rows]
    colors = [COLORS[r["family"]] for r in rows]
    hatches = ["//" if "参考切分" in r["label"] else "" for r in rows]
    bars = ax.barh(ys, vals, color=colors, height=0.68, edgecolor="white", linewidth=0.6)
    for bar, h in zip(bars, hatches, strict=True):
        if h:
            bar.set_hatch(h)
            bar.set_alpha(0.55)
        bar.set_edgecolor("white")
    ax.set_xlim(0, max(vals) * 1.16)
    for y, v in zip(ys, vals, strict=True):
        ax.text(v + max(vals) * 0.012, y, f"{v:.2f}%", va="center", fontsize=8.2)
    ax.set_yticks(ys)
    ax.set_yticklabels([clean_label(r["label"]) for r in rows], fontsize=8.6)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=11, pad=10)
    ax.grid(axis="x", color="#d9d9d9", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", length=0)
    ax.set_xlabel("百分比（%）", fontsize=8.5)

fig.suptitle("新 G2PW 清洗版 Nova benchmark：各系统准确率（5,700 句）", fontsize=14, y=0.985)
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=3, frameon=False, fontsize=9.5)
fig.text(
    0.5,
    0.012,
    "越低越好；归一化口径（她/它→他、的/地/得→的、其它→其他）；Nova-eval 5,725 句中可评 5,700 句（≤32 音节）。"
    "\n斜线浅色柱 = 使用评测集参考读音切分的诊断上界，不可直接上线。",
    ha="center",
    va="bottom",
    fontsize=8,
    color="#555555",
)
fig.tight_layout(rect=(0.0, 0.055, 1.0, 0.92))
fig.savefig(OUT / "ser_cer_comparison.png", dpi=220)
plt.close(fig)

# ---------------- Figure 2: old → new change ----------------
rows2 = sorted(DATA, key=lambda r: r["delta_ser"])
fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.0), sharey=True)
ys = list(range(len(rows2)))
for ax, key, title in (
    (axes[0], "delta_ser", "ΔSER（新 − 旧，百分点）"),
    (axes[1], "delta_cer", "ΔCER（新 − 旧，百分点）"),
):
    vals = [r[key] for r in rows2]
    colors = ["#009E73" if v < 0 else "#D55E00" for v in vals]
    ax.barh(ys, vals, color=colors, height=0.68, edgecolor="white", linewidth=0.5)
    ax.axvline(0, color="#333333", linewidth=0.9)
    lim = max(abs(v) for v in vals) * 1.35 + 0.02
    ax.set_xlim(-lim, lim)
    for y, v in zip(ys, vals, strict=True):
        ax.text(v + (0.015 if v >= 0 else -0.015) * lim / 0.15 * 0.15, y, f"{v:+.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8.2)
    ax.set_yticks(ys)
    ax.set_yticklabels([clean_label(r["label"]) for r in rows2], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=11, pad=10)
    ax.grid(axis="x", color="#d9d9d9", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", length=0)
    ax.set_xlabel("百分点（pp）", fontsize=8.5)

fig.suptitle("读音清洗对结果的影响（同一批 5,700 句）", fontsize=14, y=0.985)
fig.text(
    0.5,
    0.012,
    "绿色 = 新读音让错误率下降（变好）；橙色 = 变差。新 = G2PW 逐字重标 + 独立复核；旧 = Nova 原 pypinyin。"
    "\n知意为增量重跑（137 句读音变化重跑 + 其余 5,588 句旧预测复用，20 句样本已验证输出逐句一致）。",
    ha="center",
    va="bottom",
    fontsize=8,
    color="#555555",
)
fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.935))
fig.savefig(OUT / "old_vs_new_change.png", dpi=220)
plt.close(fig)
print("wrote", OUT / "ser_cer_comparison.png")
print("wrote", OUT / "old_vs_new_change.png")
