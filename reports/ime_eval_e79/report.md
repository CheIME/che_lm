# che_lm 最终模型（Epoch 79）评测：音节切分对照、上下文、与 Rime+万象 对比

## 0. 快照、环境与口径

- **模型**：用户提供的 `D:\MotrixNextDownloads\best.pt`，复制为 `checkpoints/v2/best_e79.pt` / `best.pt`。169,663,169 B，md5 `fbe81935bb55301b6c06ab8240aa0203`，**Epoch 79**，global_step 326,507；val loss 0.1708，**CharAcc 95.62% / SentAcc@1 86.32%**（有上文 96.06% / 87.89%；零上文 94.14% / 79.96%）。配置仍是 6L×384、seq 96=63+1+32、词表 8960、14,126,592 参数。
- **环境**：Intel Core Ultra 9 285H、Intel AI Boost NPU、Windows 11；评测结束时 `powercfg /getactivescheme` = **Performance**（不是昨晚静音模式的数字，延迟不可直接与上一份报告混比）。NPU 走 OpenVINO f16（插件不支持 bf16），CPU 走 PyTorch fp32；embedder / lm_head / 同音 mask 在 CPU fp32。
- **语料**：同 v1/v2 报告冻结的 Nova-eval **5,725 句**（23 领域；归一化 她/它→他、的/地/得→的、其它→其他；strict 同时给出）。chelm `max_py_len=32`，5,725 句中 25 句跳过，主表用 **5,700 句（≤16 音节的 5,041 句子集另列）**；跳过的 25 句按错误计的全集口径见 §2.3。
- **本次为评测改的代码**：
  - `src/che_lm/eval/chelm.py`：`build_runner(..., seg_top_k=3)` 现在真正把 `seg_top_k` 传给 `CheLMRunner`（此前 CLI 的 `--seg-top-k` 是死参数，一直固定用 3）。
  - `scripts/eval/run_chelm.py`：新增 `--seg-file PATH --seg-key {rime,gold,ours_top1}` 显式音节切分；记录到 run_meta。
  - 新增 `scripts/eval/build_chelm_segmentations.py`：对每个 case 产出金标 / Rime / 我们 Top-1 三套音节切分。
- **Rime 分词来源**：隔离运行时 librime 1.18.0 + `rime_frost`（commit b3155e53）+ 万象 gram（sha256 `f524299e…`）。喂入连续全拼后读取 `RimeContext.composition.preedit`（rime_frost 显示为空格分隔的音节，如 `hu nan yong xing fa yuan jin ri cheng`），按空格切成音节序列；5,725 句全部 `''.join(tokens) == raw`，0 条解析失败。提取时 patch 与 Rime+万象评测一致（用户词库关闭）。
- **Rime 对照结果引用**：上一轮同一冻结语料、同一隔离环境的 Rime+万象（5,700 句口径）：无上文 **39.19% / 8.61%**，加上下文 **39.51% / 8.70%**（SER / CER）。

## 1. 结论先说

1. **主要问题不在 DP 分词器“完全不会切”，而在“喂了 Top-3 路径让模型自己挑”**。E79 上：
   - 我们的 Top-3 口径（当前推理默认）带上下文：**SER 41.18% / CER 9.78%**；
   - 只用我们的 Top-1 切分：**SER 38.18% / CER 7.36%**（CER **−2.42 pp**，95% CI [−2.64, −2.21]；SER −3.00 pp）；
   - 用 Rime 切分：**37.44% / 7.23%**；用金标切分：**37.11% / 6.98%**（金标是上界）。
   - 只用 Top-1 还让 NPU 单句 p50 从 13.2 ms 降到 **4.8 ms**（单路径前向，约 2.7× 加速）。
2. **我们的 `PinyinSegmenter` 确实有两个真实缺陷**（但不占主因）：全音节一律 −1 分，**音节越少得分越高**（倾向合并：`qu an→quan`、`qi e→qie`、`tian qi e→tian qie`）；同音节数时按插入顺序破平局（`fang an → fan gan`、`guan ai → gua nai`、`ying an → yin gan`）。Top-1 与金标读音一致率 **5,596/5,700 = 98.18%**，Rime 是 **5,628/5,700 = 98.74%**（`ours` 错 `Rime` 对 90 句，`Rime` 错 `ours` 对 58 句，都错 14 句）。
3. **E79 + 好切分 + 上下文已经超过 Rime+万象**：
   - 无上文：Rime+万象 39.19%/8.61%；E79 金标切分 43.04%/8.56%（CER −0.05 pp，CI 含 0，基本打平），Rime 切分 43.35%/8.81%（+0.18 pp，CI 含 0），我们的 Top-1 44.04%/8.96%（+0.35 pp，显著更差一点）。
   - 有上文：Rime+万象+上文 39.51%/8.70%；**E79 金标 37.11%/6.98%（CER −1.72 pp）、Rime 切分 37.44%/7.23%（−1.49 pp）、我们的 Top-1 38.18%/7.36%（−1.34 pp），均显著优于 Rime+万象+上文**；只有当前默认 Top-3 仍差（41.18%/9.78%，+1.08 pp）。
4. **修正此前结论**：E44 时我们看到“纯字模型落后 Rime+万象约 3 pp CER”，其中一大半其实是 Top-3 切分路径选择造成的（E79 Top-3 中 16.6% 句子选了非金标切分，占 53% 的编辑量）。把切分固定后，E79 的字模型+上下文已经追平/反超 Rime+万象；纯简拼与长句仍是明显弱项。

## 2. 不同切分下的准确度

### 2.1 主表（5,700 句，≤32 音节，NPU）

| 音节切分来源 | 无上文 SER | 无上文 CER | +上文 SER | +上文 CER | strict 无上文 / +上文 CER | NPU p50 / p95 / p99（无上文） |
|---|---:|---:|---:|---:|---:|---:|
| 我们 Top-3（当前默认） | 46.91% | 11.82% | 41.18% | 9.78% | 12.14% / 10.01% | 13.17 / 15.62 / 16.98 ms |
| 我们 Top-1 | 44.04% | 8.96% | 38.18% | **7.36%** | 9.28% / 7.59% | **4.80 / 5.97 / 7.03 ms** |
| Rime（preedit） | 43.35% | 8.81% | 37.44% | **7.23%** | 9.13% / 7.47% | 4.64 / 5.78 / 7.29 ms |
| 金标读音（上界） | 43.04% | 8.56% | 37.11% | **6.98%** | 8.88% / 7.21% | 4.70 / 5.78 / 6.62 ms |

- Rime 切分臂有 1 句 `no_candidates`（ID 1467：Rime 切出非标准音节 `hon`，不在 chelm 词表/音节集中），在表中按错计入；SER 的真实影响 ≤0.02 pp。其余所有运行 0 非 skip 失败。
- CPU（仅 Top-3 主口径）复测：无上文 46.86% / 11.85%，+上文 41.21% / 9.79%；与 NPU 差 ≤0.05 pp。
- 5,041 句（≤16 音节）：Top-3 无/有上文 45.31%/12.90% → 39.63%/10.55%；Top-1 42.21%/9.54% → 36.46%/7.70%；Rime 41.58%/9.37% → 35.77%/7.56%；金标 41.26%/9.14% → 35.43%/7.33%。

### 2.2 配对 bootstrap（5,700 句，ΔCER 为后项−前项）

| 对照 | ΔCER（pp） | 95% CI | 修正 / 破坏 / 改变 |
|---|---:|---|---|
| Top-3 → Top-1（无上文） | **−2.87** | [−3.11, −2.65] | 214 / 50 / 1,014 |
| Top-3 → Top-1（+上文） | **−2.42** | [−2.64, −2.21] | 223 / 52 / 905 |
| Top-3 → 金标（+上文） | −2.80 | [−3.00, −2.60] | 232 / 0 / 837 |
| Top-1 → Rime 切分（+上文） | −0.15 | [−0.25, −0.06] | 55 / 13 / 149 |
| Top-1 → 金标切分（+上文） | −0.38 | [−0.46, −0.31] | 61 / 0 / 104 |
| Rime 切分 → 金标（+上文） | −0.23 | [−0.29, −0.17] | 19 / 0 / 71 |
| Rime+万象+上文 → E79 金标+上文 | **−1.72** | [−2.00, −1.43] | 724 / 587 / 2,507 |
| Rime+万象+上文 → E79 Rime 切分+上文 | **−1.49** | [−1.77, −1.21] | 705 / 587 / 2,492 |
| Rime+万象+上文 → E79 Top-1+上文 | **−1.34** | [−1.63, −1.04] | 704 / 628 / 2,548 |
| Rime+万象+上文 → E79 Top-3+上文 | +1.08 | [+0.72, +1.43] | 643 / 738 / 2,703 |

无上文时对 Rime+万象（39.19%/8.61%）：Top-3 +3.22 pp（更差），Top-1 +0.35 pp（[+0.07,+0.63] 略差），Rime 切分 +0.18 pp（CI 含 0），金标 −0.05 pp（CI 含 0）。有上文时方向反转为 E79 明显更好，但必须是 Top-1 / Rime / 金标切分；Top-3 仍差 1.08 pp。

### 2.3 全集 5,725 句口径（25 句 skip 计错）

| 运行 | SER | CER |
|---|---:|---:|
| E79 Top-3 无上文 / +上文 | 47.14% / 41.43% | 13.20% / 11.18% |
| E79 Top-1 无上文 / +上文 | 44.28% / 38.45% | 10.37% / 8.80% |
| E79 Rime 切分 无上文 / +上文 | 43.60% / 37.71% | 10.23% / 8.68% |
| E79 金标切分 无上文 / +上文 | 43.28% / 37.38% | 9.98% / 8.43% |

### 2.4 E44 → E79（同为我们的 Top-3 推理口径，5,700 句）

- 无上文：SER 52.53%→46.91%，CER 14.15%→11.82%（−2.32 pp，CI [−2.60, −2.05]）；修正 482 / 破坏 162 / 改变 2,173 句。
- 有上文：SER 47.33%→41.18%，CER 11.73%→9.78%（−1.96 pp，CI [−2.21, −1.70]）；修正 527 / 破坏 176 / 改变 2,003 句。
- 即“训练更多 epoch”本身贡献约 2 pp CER；去掉 Top-3 的多余切分路径再贡献 2.4–2.9 pp；两者叠加后 E79 + 上下文 + Top-1 的 CER 7.36% 已优于 Rime+万象+上文 8.70%。

## 3. 分词到底哪里有问题

### 3.1 三种切分与金标的音节一致率

| 切分 | 与金标音节序列完全一致（5,725） | 5,700 可评集 | 备注 |
|---|---:|---:|---|
| Rime `composition.preedit` | 5,652（98.72%） | 5,628/5,700（98.74%） | 有 1 句出现非标准音节 `hon` |
| 我们 Top-1 | 5,596（97.72%） | 5,596/5,700（98.18%） | 25 句 >32 音节本来为空 |
| 我们 Top-3 含金标路径 | 5,693（99.44%，但 25 句 >32 音节为空） | **5,693/5,700（99.88%）** | 只漏 7 句 |
| 我们 Top-1 与 Rime 一致 | 5,550（96.94%） | — | 差异 175 句 |

Top-1 与 Rime 对金标的差异（5,700 句）：**Rime 对 / 我们对 90 句；我们对 / Rime 错 58 句；都错 14 句**；其余 5,538 句一致。Rime 更优但没有压倒性优势。

### 3.2 `PinyinSegmenter` 的两个具体缺陷

1. **音节数偏置**：`segmenter.py` 对每个完整音节统一打 −1 分，DP 最大分路径等价于“音节数最少”的合法切分。只要两个音节合并后仍是合法音节，合并路径分数更高。例：
   - 金标 `qu an`（曲安）→ Top-1 `quan`（IDs 331：`醋酸曲安奈德` → `醋酸全奈德`）
   - 金标 `qi e`（企鹅/气呃）→ Top-1 `qie`；金标 `tian qi e` → `tian qie`（ID 952：`天气恶劣` → `天怯劣`）
   - 金标 `yi liao ...` vs 合并；这类合并让 Top-1 丢音节边界，后续字符全对也救不回。
2. **同分破平局任意**：两个切分音节数相同（每音节都 −1）时比分完全相同，由路径插入顺序决定胜负。例：
   - `fang an`（方案）vs `fan gan`（ID 367：`诊疗方案` → `诊疗饭干`）
   - `guan ai`（关爱）vs `gua nai`（ID 434）
   - `ying an`（应安）vs `yin gan`（ID 170）
   - `dian ying a`（电影啊）vs `dian yin ga`（ID 565）
   - `qin ai`（亲爱）vs `qi nai`（ID 672）
3. **真正最大的坑是推理端把 Top-3 全部喂给模型**：Top-1 错、但金标在 Top-3 里的比例很高（Top-3 含金标 99.88%），可模型并没有能力从 3 条候选里选对，反而经常选到分数较低/荒谬的合并路径。E79 Top-3 反推：**948/5,700 句（16.6%）用了非金标路径（全部是错句），贡献 53.0% 的编辑量**；加同上文后降到 836 句（14.7%），仍占 53.0%。这就是为什么 Top-1 切分反而比 Top-3 高 2.4–2.9 pp CER、且快约 2.7 倍。

### 3.3 Rime 的 preedit 也不是完美分词

- 典型 Rime 错切：`凸点` → `tu di an`（金标 `tu dian`）、`权利` → `qu an li`（金标 `quan li`）、`天榜` → `ti an bang`（`tian bang`）、`凸现` → `tu xi an`（`tu xian`），以及 ID 1467 的 `hon`。这些例子我们的 Top-1 反而是对的。
- 但反过来我们的合并/破平局错切（上节示例）都被 Rime 切对；整体净差 32 句（90 vs 58）。因此**修分词器值得做，但收益量级约 0.15–0.4 pp CER**；“只用 Top-1 丢掉 Top-3”收益是 **2.4–2.9 pp CER**，优先级高得多。
- 金标切分下 E79 仍不是 100% 正确：CER 6.98%、SER 37.11%，剩余错误是同音字选错与字符模型本身容量/数据限制，不是分词。

## 4. 上下文影响（E79）

在相同切分下，加上文对 E79 的收益：

| 切分 | 无上文 SER/CER | +上文 SER/CER | ΔCER（95% CI） | 修正/破坏 |
|---|---|---|---|---|
| 我们 Top-3 | 46.91% / 11.82% | 41.18% / 9.78% | −2.05 pp [−2.30, −1.80] | 451 / 124 |
| 我们 Top-1 | 44.04% / 8.96% | 38.18% / 7.36% | −1.60 pp [−1.75, −1.45] | 427 / 93 |
| Rime 切分 | 43.35% / 8.81% | 37.44% / 7.23% | −1.58 pp [−1.73, −1.43] | 432 / 95 |
| 金标切分 | 43.04% / 8.56% | 37.11% / 6.98% | −1.58 pp [−1.73, −1.43] | 436 / 98 |

- 上下文收益在所有切分下稳定在 **~1.6 pp CER / ~5–6 pp SER**；这里不是靠修切分边界就能替代的，字级模型确实在用前文。
- 对比 Rime+万象：上文只使其 SER 39.19%→39.51%、CER 8.61%→8.70%（+0.09 pp，略负，总体几乎没用；详见 `reports/ime_eval_v2/report.md`）。**上下文是 chelm 的结构性优势**；但在 E79 之前它被分词路径错误盖住了。

## 5. 性能（本次 Performance 电源方案，非静音）

| 运行（NPU，5,700 可评集） | p50 | p95 | p99 |
|---|---:|---:|---:|
| E79 Top-3 无上文 | 13.17 ms | 15.62 ms | 16.98 ms |
| E79 Top-3 +上文 | 13.13 ms | 15.51 ms | 16.67 ms |
| E79 Top-1 无上文 | **4.80 ms** | 5.97 ms | 7.03 ms |
| E79 Top-1 +上文 | 4.87 ms | 6.01 ms | 7.12 ms |
| E79 Rime 切分 无上文 | 4.64 ms | 5.78 ms | 7.28 ms |
| E79 CPU Top-3 无上文 / +上文 | 31.25 / 30.92 ms | 36.26 / 36.07 ms | 39.04 / 39.03 ms |

- 这是 **Performance** 电源方案下的数字，不能和昨晚静音模式的 E44/Rime 数值直接比；但与同一轮下的 Top-1 对比，**单路径后延迟从 13.2→4.8 ms（约 2.7× 更快）**。
- Rime+万象上一轮的解码 p50 17.1 ms（不含建会话）；所以 E79 Top-1 在 NPU 上已比 Rime+万象快 3 倍多，同时精度（带上下文）更高。

## 6. 训练日志分析摘要

详见同目录 [`train_log_analysis.md`](train_log_analysis.md)。

- 完整 80 epoch 运行（Batch 1024）：17:57→次日 05:03，约 11h06m；平均 490.1s train + 4.0s val / epoch，约 8.6k 样本/s。
- **Epoch 79 是 best**（也是本次下载的 `best.pt`）：SentAcc 86.32% / CharAcc 95.62%；Epoch 80 为 86.31% / 95.61%，没有刷新。
- val_loss 0.6687→0.1708 持续下降；train_loss 2.005→0.448；末 10 epoch 仅 +0.37 pp SentAcc，已进入平台期；无过拟合迹象。
- 有上文 87.89% vs 零上文 79.96%（+7.93 pp SentAcc），与评测侧上下文收益方向一致。
- 分长度 e79：1–4 字 90.11%、5–8 字 82.40%、9–16 字 75.49%、17–32 字 65.38%；长句从 e1 的 13.46% 提升最大，但绝对值仍最低。
- 分来源 e79：最高 mnbvc_blog 92.8% / industry_tech 92.2% / industry_fin 91.4%，最低 mnbvc_forum 82.2% / hplt_zh 83.7% / coig 83.8%（spread 10.6 pp）。
- 探针 7 项中 6 项通过；**纯简拼** `w m q ch h g` → “我们去吃喝过”（应为“我们去吃火锅”）失败。末位半码、零上文长句和 4 个同音消歧通过。

## 7. 建议（按收益/代价排序）

1. **立即把推理默认从 Top-3 改为 Top-1**：`cli_ime.py` 第 116 行 `segmenter.segment(raw_pinyin, top_k=3)` 和 `chelm.py` / `run_chelm.py` 的默认 `seg_top_k=3` 改为 1。按本次 5,700 句实测：带上下文 SER −3.00 pp、CER −2.42 pp，NPU p50 13.2→4.8 ms；无上下文 CER −2.87 pp。改动一行级别，风险低（仍然保留 top_k 参数给以后搜索）。
2. **修 `PinyinSegmenter` 的分数**：不要对每个完整音节一律 −1（这会偏爱合并长音节）；至少改成按音节长度或词频/词典概率打分，并在 Top-1 上打破同分插入顺序。目标是把 Top-1 与金标一致率从 98.18% 提到 Rime 的 ~98.74% 或更高；理论收益约 0.15–0.4 pp CER（到金标上界 0.38 pp），小于第 1 项但值得做。
3. **不要把 Rime 的 `preedit` 直接当生产分词**（它不是为 chelm 设计的，还有 `hon` 这种非标准 token）；如果做离线对照，它是有用的“第二意见”。
4. 词/上下文方向：E79 金标切分+上下文已到 37.11% / 6.98%，超过 Rime+万象+上下文；要继续冲精度，重点应该是**字模型的同音字/词级先验**（词表、词级重排/输出约束）和**纯简拼/长句**，而不是再训练更多 epoch。

## 8. 产物与复现

- 本次 10 组评测 artifacts：`evals/chelm/artifacts/v2_e79_npu_{ours3,ours3_ctx,ours1,ours1_ctx,rime,rime_ctx,gold,gold_ctx}/`、`v2_e79_cpu_{ours3,ours3_ctx}/`（predictions.jsonl / summary.json / run_meta.json）。
- 分词数据：`evals/chelm/seg/nova_full_segmentations.json`；本目录保存压缩版 `nova_full_segmentations.json.gz`、提取日志 `segmentation_extraction.log`、分析输出 `segmentation_analysis.txt`、全部 summary/meta JSON。
- 训练日志分析：`reports/ime_eval_e79/train_log_analysis.md`。

```powershell
$env:PYTHONIOENCODING='utf-8'
$ck = 'checkpoints/v2/best_e79.pt'
# 1) 生成三种切分（首次约 4–5 分钟，会部署隔离 Rime 并加载万象 gram）
uv run python scripts/eval/build_chelm_segmentations.py --cases full
# 2) 当前默认 Top-3 vs 只取 Top-1（NPU）
uv run python scripts/eval/run_chelm.py --device npu --cases full --run v2_e79_npu_ours3 --ckpt $ck --vocab data/vocab.json --seg-top-k 3
uv run python scripts/eval/run_chelm.py --device npu --cases full --run v2_e79_npu_ours1 --ckpt $ck --vocab data/vocab.json --seg-top-k 1
# 3) Rime / 金标切分（两者都再加 --use-context 各跑一遍）
uv run python scripts/eval/run_chelm.py --device npu --cases full --run v2_e79_npu_rime --ckpt $ck --vocab data/vocab.json --seg-file evals/chelm/seg/nova_full_segmentations.json --seg-key rime
uv run python scripts/eval/run_chelm.py --device npu --cases full --run v2_e79_npu_gold --ckpt $ck --vocab data/vocab.json --seg-file evals/chelm/seg/nova_full_segmentations.json --seg-key gold
```

> 复现时注意：`build_chelm_segmentations.py` 会把隔离运行时 `evals/rime/user/rime_frost.custom.yaml` 改成挂万象 gram；跑 `tests/eval/test_rime_backend.py` 前需用 `run_eval._write_patch(None, False)` 恢复基线（本次已恢复）。
