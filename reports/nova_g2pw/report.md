# Nova-eval 读音清洗（G2PW + 独立复核）与新 benchmark 复测

## 0. 结论

- 原 Nova-eval 的 `pinyin` 列是 pypinyin 自动标注，确有错误。用项目自带 G2PW 全量逐字重标后，5,725 句里有 **316 句 / 335 个字位**与原标注不同。
- 这 316 句交给独立子代理逐条复核（G2PW 与原 pypinyin 都不当真值）：**采纳 G2PW 127 句、保留原音 178 句、两者都部分不对 10 句、无法核实 1 句**；最终相对原 benchmark **改动 137 句 / 140 个字位**，其余保持原样。最终有 195 个差异位没有采纳 G2PW（保留原音或取第三读音）。
- 新 benchmark 已冻结，旧文件未改：
  - `evals/rime/cases/nova_full_g2pw.json`（5,725 句，sha256 `e2bb7fc2303ee61ff9cb7493d1b528a5c7922d76c28b33f370a00d8abfdbd65d`）
  - `evals/rime/cases/nova_smoke100_g2pw.json`（92 句，sha256 `d743116f4473cb952bd4ee43ab2c7f31f17c8969fe53b81bc07bdbe7073d2582`）
- 用新 benchmark 重跑后：**Rime+万象和 chelm E79 小幅变好；知意 6 个臂基本不变、略微变差（+0.00~+0.12 pp SER）**；整体结论不变。同 5,700 句上：
  - Rime+万象：无上文 SER/CER 39.19%/8.61% → **38.88%/8.53%**；+上文 39.51%/8.70% → **39.23%/8.61%**。
  - chelm E79 我们的 Top-1：44.04%/8.96% → **43.56%/8.82%**；+上文 38.18%/7.36% → **37.65%/7.22%**。
  - 读音修正带来的变化仅约 **SER −0.3~−0.5 pp / CER −0.08~−0.17 pp**，且修正的句子明显多于改坏的句子；**Top-1 远好于 Top-3、E79 + 上文 + 正确切分仍优于 Rime+万象+上文、我们的分词器 Top-1 与 Rime 仍有约 0.5 pp 句级差距**这些结论都不变。
- 知意重跑（增量，见 §2b）：feather 无上文 43.02%/10.30%、+上文 36.05%/7.99%；flash 40.89%/9.57%；mini 51.61%/13.05%；C++ 1222/1225 约 43.0%/10.3%。知意 feather+上文 SER 最低，但 CER 仍高于 chelm Top-1+上文（7.99% vs 7.22%）。

## 1. 复核过程（为什么不是直接全信 G2PW）

- G2PW 运行：`G2PWModel/` 本地模型，RTX 5060（CUDA EP），batch 256，逐句输入汉字，`normalize_syl` 统一为无调大陆拼音（ü→v）。全量 5,725 句只用了几十秒；脚本 `scripts/eval/g2pw_reannotate_nova.py`。
- 差异：316 句、335 个字位（297 句单字差异，19 句两字差异）。原始差异清单在 `g2pw_diff_cases.json`。
- **G2PW 本身有明显错误**，不能直接当标准答案。例：暂→zhan（应 zan，10 处）、括→gua（应 kuo，6 处）、携→xi（应 xie，6 处）、骤→zou（应 zhou，3 处）、苹→pin（人名杨苹应 ping）、柞→zuo（柞水应 zha）、椎→zhui 对但原 pypinyin 错等。
- 子代理复核（脚本/结构校验已通过：316/316 覆盖、长度逐一相符、无非法拼音、未改动 diffs 之外的位置）：
  - **保留原音 178 句**：例如 谁（shéi/shuí 异读并存，保留 shui）、血（书面语 xuè，保留 xue）、熟（书面/口语异读保留 shu）、以及 G2PW 明显误读的暂/括/携/骤等。
  - **采纳 G2PW 127 句**：地/的/得/了/都/还/重/长/调/行/着/和/盛/参/乐/征/仇/削/傀/弄/解/色/著/粘/柏/卜/尾/石/杉/什/椎/佛/大/勒/似/薄等；统计上 `地 di→de` 33 处、`长 zhang→chang` 19、`得 de→dei` 10、`重 zhong→chong` 7、`了 liao→le` 6、`还 hai→huan` 5 等。
  - **mixed 10 句**：540、2122、3065、3109、3873、4164、4570、4642、4734、5398（同一句里一方对一处、另一方对另一处）。
  - **不确定 1 句**：4055 杭州地名“东粮泊巷”的“泊”（po/bo 未能核实，暂留原音 po）。
- 最终相对原 pypinyin：**改 137 句 / 140 个字位**；相对 G2PW 原始输出：**有 195 个差异位没有采纳 G2PW**（保留原音或取第三读音），没有把 G2PW 的误读带进 benchmark。
- 复核产物：`g2pw_reviewed.json`、`g2pw_reviewed_summary.md`、`g2pw_diff_cases.json`、`g2pw_raw_annotations.json`（都在本目录）。

### 尚未修复/存疑（如实记录）

- 4055 “东粮泊巷” 的“泊”仍保留原音 `po`，未核实。
- 子代理发现 4244 “设置了炮台和了望塔” 中“了望塔”的“了”应为 `liao`（瞭望），但原 pypinyin 与 G2PW 都标成 `le`，该位置不在 diff 集合内，按“只改差异位”的约束未改。它只影响 1 句，本报告已记录；如需要可做一次显式 override 再复跑。
- 最终与原始 Nova 标注一致的其余 5,588 句：其中 5,409 句 G2PW 也一致；另有 179 句 G2PW 有异但复核后保留原音。两套标注一致不代表一定正确，但本次清洗已经消除两套标注的 316 句冲突。

## 2. 新 benchmark 的评测结果（5,700 可评句，NPU f16；与旧 benchmark 对照）

| 系统 | 旧 SER | 旧 CER | 新 SER | 新 CER | SER 变化 | CER 变化 |
|---|---:|---:|---:|---:|---:|---:|
| Rime+万象 无上文 | 39.19% | 8.61% | 38.88% | 8.53% | −0.31 pp | −0.08 pp |
| Rime+万象 +上文 | 39.51% | 8.70% | 39.23% | 8.61% | −0.28 pp | −0.09 pp |
| chelm E79 Top-3 无上文 | 46.91% | 11.82% | 46.51% | 11.66% | −0.40 pp | −0.16 pp |
| chelm E79 Top-3 +上文 | 41.18% | 9.78% | 40.74% | 9.61% | −0.44 pp | −0.16 pp |
| chelm E79 Top-1 无上文 | 44.04% | 8.96% | 43.56% | 8.82% | −0.48 pp | −0.14 pp |
| chelm E79 Top-1 +上文 | 38.18% | 7.36% | 37.65% | 7.22% | −0.53 pp | −0.14 pp |
| chelm E79 Rime切分 无上文 | 43.35% | 8.81% | 42.88% | 8.67% | −0.47 pp | −0.14 pp |
| chelm E79 Rime切分 +上文 | 37.44% | 7.23% | 36.91% | 7.09% | −0.53 pp | −0.14 pp |
| chelm E79 参考切分 无上文 | 43.04% | 8.56% | 42.56% | 8.42% | −0.48 pp | −0.14 pp |
| chelm E79 参考切分 +上文 | 37.11% | 6.98% | 36.58% | 6.84% | −0.53 pp | −0.14 pp |

（全 5,725 句、含 25 句 >32 音节 skip 计错：新 Rime+万象 39.00%/8.48%；新 chelm Top-1+上文 37.92%/8.66%；新 chelm 参考切分+上文 36.86%/8.29%。）

配对 bootstrap（旧 → 新，同 5,700 句）：Rime+万象 无/有上文 CER −0.08/−0.09 pp（CI 均不含 0），chelm 各臂 −0.14~−0.16 pp；修正句数 21–33、破坏 1–5 句（chelm） / 23 与 21 修正、5 句破坏（Rime）。即读音修正系统性地让结果变好，但幅度很小。

新 benchmark 内部关键对比（同 5,700 句）：

- Top-3 → Top-1：无上文 CER −2.84 pp（[−3.07, −2.63]，修正 218 / 破坏 50），有上文 −2.40 pp（[−2.62, −2.18]，修正 228 / 破坏 52）。
- chelm Top-1 +上下文 7.22% vs Rime+万象 +上下文 8.61%：**chelm 仍好 1.39 pp CER**（旧 benchmark 上 1.34 pp）；无上文时 Rime 8.53% vs Top-1 8.82%（Rime 仍略好 0.29 pp）。
- chelm 参考切分 +上下文 6.84% vs Rime+万象 +上下文 8.61%：参考切分上界仍最好；Rime 切分 7.09%。
- 分词与参考答案（新）：Rime `preedit` 与参考切分句子完全一致 **5,627/5,700 = 98.72%**；我们的 Top-1 **5,596/5,700 = 98.18%**；两者都错 14 句（Rime 对/我们对 90，我们对/Rime 错 59）。与旧 benchmark 基本相同（Rime 5628→5627，ours 5596 不变）。

## 2b. 知意（Zhiyi）重跑

知意模型读取的是每句的逐字音节列表；新 benchmark 只有 137 句的音节列表发生变化。因此采用**增量重跑**：137 句用新读音重跑，5,588 句未变输入的旧预测复用；合并后按新 benchmark 重新算分。先做了确定性抽样验证：随机等距取 20 句未变句子，feather / mini / flash / C++ 1222 / C++ 1225 的新跑输出与旧预测 **20/20 逐句一致**。合并脚本与明细见 `zhiyi_summary.json`、`summary_zhiyi_g2pw_*.json`、`meta_zhiyi_g2pw_*.json`；旧基准的知意结果仍为原 artifact。

新 benchmark（5,700 句口径）结果：

| 知意臂 | 旧 benchmark SER/CER | 新 benchmark SER/CER | ΔSER / ΔCER（pp） |
|---|---:|---:|---:|
| feather，无上文 | 43.02% / 10.28% | 43.02% / 10.30% | +0.00 / +0.02 |
| feather，+上文 | 35.93% / 7.96% | 36.05% / 7.99% | +0.12 / +0.04 |
| mini，无上文 | 51.60% / 13.03% | 51.61% / 13.05% | +0.02 / +0.02 |
| flash，无上文 | 40.81% / 9.53% | 40.89% / 9.57% | +0.09 / +0.04 |
| C++ 引擎 1222，无上文 | 42.98% / 10.25% | 43.00% / 10.27% | +0.02 / +0.02 |
| C++ 引擎 1225，无上文 | 42.96% / 10.29% | 42.96% / 10.31% | +0.00 / +0.02 |

（全 5,725 句含 skip 口径：新 feather 43.27%/10.81%，+上文 36.33%/8.53%，mini 51.83%/13.55%，flash 41.15%/10.12%，1222 43.25%/10.78%，1225 43.21%/10.82%。）

- 与 Rime/chelm 相反，**读音修正让知意各臂略微变差**（SER +0.00~+0.12 pp、CER +0.02~+0.04 pp）；新旧对比非常小，但方向一致。137 句改动子集上更明显（例如 feather +上文 的 137 句 SER 53.28%→58.39%，CER 12.75%→14.06%），但这 137 句样本小，且说明知意的训练/推理读音约定可能与修正后的写法规格存在差异，不能简单归因为模型能力。
- 新 benchmark 下：**知意 feather +上文 SER 36.05%** 是所有非诊断系统中最低的 SER，但 CER 7.99% 高于 chelm E79 的 Top-1+上文（37.65% / 7.22%）、Rime 切分（36.91% / 7.09%）和诊断上界（36.58% / 6.84%）；flash 无上文 40.89% / 9.57%，是知意无上文里最好的；C++ 引擎两版约 43.0% / 10.3%，mini 最弱（51.61% / 13.05%）。
- 延迟说明：增量的 137 句是现在测的，其余 5,588 句的 latency 复用旧运行；因此**这批 summary 的延迟不可跨臂比较**，本报告不重新呈现知意延迟。旧基准的知意耗时（feather CPU ~1,705 s、mini ~1,488 s、flash ~9,595 s、引擎 ~480 s）仍记录在旧 artifact 中。
- 未重跑：GPU（CUDA/DirectML）路径在此前已证实组句图不可用；本次没有新增 GPU 尝试。

## 3. 结论与建议

1. **原 benchmark 确实有读音标注错误，但量级没有改变模型排名或结论**。修正 140 个字位后，各系统 SER 降 0.3–0.5 pp、CER 降 0.08–0.17 pp；原因是这些错误读音影响的多是自己本来也会错的句子，或改对的与改坏的相抵后仍净正向。
2. **新的默认 benchmark 建议改用 `nova_full_g2pw.json`**；旧 `nova_full.json` 保留用于对照；两者 meta 都含来源与 review 信息。后续新评测（含知意/旧 v1 等）建议都在新文件上跑。
3. 本轮已重跑当前主线：**Rime+万象**、**chelm E79（Top-3/Top-1/Rime 切分/参考切分 × 有/无上下文）** 和 **知意 6 个臂**（feather 无/有上文、mini、flash、C++ 引擎 1222/1225）。知意采用增量重跑（见 §2b），更早的 chelm v1 / E44 没有在这版 benchmark 上重跑。
4. 图表：`charts/ser_cer_comparison.png`（新 benchmark SER/CER 总览）与 `charts/old_vs_new_change.png`（读音清洗前后的变化）。
4. 仍需记住：新 benchmark 的参考读音是“G2PW + 独立复核 + 原 pypinyin”的工程折中，不是人工逐字金标准；已知残留 4244“了望塔”和 4055“泊巷”的“泊”。此外，分词误差与字模型同音错误的主结论（Top-1 比 Top-3 好约 2.4–2.8 pp CER）不受读音清洗影响。

## 4. 产物与复现

- 新 benchmark：`evals/rime/cases/nova_full_g2pw.json`、`evals/rime/cases/nova_smoke100_g2pw.json`。
- 标注与复核：`reports/nova_g2pw/g2pw_raw_annotations.json`（G2PW 原始）、`g2pw_diff_cases.json`（316 句差异）、`g2pw_reviewed.json`（复核后，151 KB）、`g2pw_reviewed_summary.md`。
- 分析与评测摘要：本目录 `benchmark_analysis.txt`、`segmentation_extraction_g2pw.log`、`summary_*` / `meta_*` JSON（新 Rime+万象两臂、新 chelm E79 八臂、新知意六臂），以及 `nova_full_g2pw_segmentations.json.gz`。
- 知意增量重跑：`zhiyi_summary.json`、`summary_zhiyi_g2pw_*.json`、`meta_zhiyi_g2pw_*.json`、`zhiyi_changed_cases.json`、`zhiyi_changed_rerun.log`；旧预测复用的确定性抽样为 20 句（feather/mini/flash/C++ 1222/1225 全一致）。这些 summary 的延迟混合了新测与旧值，仅用于精度对照。
- 图表：`charts/ser_cer_comparison.png`、`charts/old_vs_new_change.png`，数据 `chart_data.json`，脚本 `make_charts.py`（`uv run --with matplotlib python reports/nova_g2pw/make_charts.py`）。
- 脚本：`scripts/eval/g2pw_reannotate_nova.py`、`scripts/eval/build_g2pw_cases.py`、`scripts/eval/build_chelm_segmentations.py`。

```powershell
$env:PYTHONIOENCODING='utf-8'
# 1) G2PW 重标 + 差异清单
uv run python scripts/eval/g2pw_reannotate_nova.py --in-cases evals/rime/cases/nova_full.json --raw-out reports/nova_g2pw/g2pw_raw_annotations.json --diff-out reports/nova_g2pw/g2pw_diff_cases.json
# 2) 子代理复核 g2pw_diff_cases.json -> g2pw_reviewed.json（人工/agent 审阅步骤）
# 3) 构建新 benchmark（不改原文件）
uv run python scripts/eval/build_g2pw_cases.py
# 4) 新 benchmark 切分
uv run python scripts/eval/build_chelm_segmentations.py --cases-file evals/rime/cases/nova_full_g2pw.json --out evals/chelm/seg/nova_full_g2pw_segmentations.json
# 5) Rime+万象 与 chelm E79 重跑见 reports/ime_eval_e79/report.md 同类命令，--cases-file 指向 nova_full_g2pw.json
```
