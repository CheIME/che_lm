# che-lm v2 训练准备：语料统一方案 + 上下文长度评估

> 日期：2026-12-30（第 2 稿，已按决策更新）  
> 范围：`data/clean_v2`（37 片，1,849,348 行 / 1.965 亿字）与 `data/clean_v3`（43 片，2,000,000 行 / 3.028 亿字）作为 v2 模型的数据源。本文只给方案与评估，未启动注音/编码/训练。  
> "统一后"数字来自对全量 385 万行按 §3 规则的**只读模拟**；NPU/CPU/iGPU 延迟来自按 `bench_scales_npu.py` 同样方法跑的 **OpenVINO 静态图微基准**（B=1，30 次预热后 300 次取 P50/P95）；训练耗时来自合成 batch 的 GPU 微基准并用 v1 `train.log` 锚定。

## 0. 已定决策

| 项 | 决定 |
|---|---|
| 行长上限 | **维持 200**（输入法吃不下更长） |
| 短行 | **不合并**；只丢"一两个词"的极短行（汉字 <4），其余按原样保留，靠 PAD 对齐 |
| 标点规范化 | **不做**，沿用 v1/v3 拉取阶段的做法 |
| 来源加权 | **首轮不加** |
| 字幕比重 | **≤15%**，正式语料为主；统一后字幕占 12.7% 行 / 1.4% 字符，已满足，不设上限 |
| v2 模型 | **6L×384**（6 层、H=384、6 头、FFN 1536，13.46M 参数） |
| seq_len | **96 = 63 上文 + SEP + 32 拼音** |
| epoch | **≥ 80**（v1 是 200）；训练放云端，本地不跑（噪音） |

## 1. 现状（已核实）

| 项 | 现状 |
|---|---|
| v2 语料 | 全部 24–200 字：hplt_zh 80 万、industry_news 50 万、industry_tech 30 万、wildchat_user 14.9 万、industry_fin 10 万行 |
| v3 语料 | 两批口径混合：`zhihu_kol`+`coig_cqia` 56 万行是旧 24–200 口径；`mnbvc_subtitle/zhihu/forum/blog` 144 万行**不限长度**（<24 字 42%，>200 字 10.5%，最长 102,368 字） |
| 现有注音脚本 | `annotate_g2pw.py` 从 HF fineweb-2 拉原始文档，自带 `split_and_clean`（24–200），输出 `data/annotated`；没有本地 parquet 入口 |
| 现有编码脚本 | `encode_dataset.py` 要求编码后 ≥20 token 且汉字 ≥16、`n<24` 直接淘汰、标点占比 >25% 淘汰；**按行序 98/2 切 train/val**；`.pt` 无来源列 |
| v1 训练集 | 366,129 行 / 2,604 万 token（fineweb-2）；4L×256、seq 64 = 47 + SEP + 16，5.03M 参数；val CharAcc 93.0% / SentAcc@1 78.5% |
| 硬件 | Core Ultra 9 285H（NPU: Intel AI Boost，iGPU: Arc 140T）+ RTX 5060 Laptop 8 GB；v1 训练 6,150 样本/s（seq 64，B=256） |

按旧注音门槛（24–200 字）测算，v3 只有 44.9% 行 / 33.9% 字符能直接通过——所以要改的是注音/编码脚本，不是回退 v3 的拉取阶段。

## 2. 统一目标格式

一条"语段"= **汉字 ≥4，长度 ≤200**（尾部合并允许到 240）。短行（字幕台词、论坛短回复、问题标题）保持原样不切不合，边界本身就是完整的；打包时由 `FixedAnchorPacker` 右对齐上文、PAD 补齐，注意力掩码屏蔽 PAD，模型侧不需要改。

| 列 | 类型 | 说明 |
|---|---|---|
| `text` | string | 统一后的简体语段 |
| `source` | string | 来源名（11 个）；编码时映射为 uint8 `row_source` |
| `doc_id` | int64 | 原始行的归一化哈希；长行切出的所有段共享，用于文档级 train/val 切分 |
| `pinyins` | string | 注音阶段追加，空格分隔、长度 = len(text) |

`.pt` 在 v1 四个数组之外新增 `row_source`(uint8) 与 `row_doc`(int64)，以后按来源加权或重新切分都不必重新编码。

## 3. 流水线改动（4 步）

### 3.1 `scripts/unify_corpus.py`（新增）

输入 `clean_v2` + `clean_v3`，输出 `data/unified/shard_*.parquet`。逐行规则：

1. **短行（<24 字）**：汉字数 <4 丢弃（字幕里"好的/是啊/嗯"这类一两个词的行，占字幕 3.3%）；其余**原样保留**。
2. **长行（>200 字）**：按 `。！？；\n` 以及后接空格/行尾的半角 `. ? !` 切句，贪心拼到 ≤200；单句仍超长再按 `，、,；：:` 切；仍超长硬切 200。尾部 <24 字并入上一段（结果 ≤240），否则丢弃。
3. **24–200 字行**：直通。
4. **去重**：归一化哈希（去非汉字/字母/数字、小写，blake2b 8 字节），v2+v3 全局、跨源、先到先得。
5. **`doc_id`**：原始行归一化文本的哈希。
6. 输出统计写 `data/unified/stats.json`：每源 in/out 行数字符、长度直方图、句末率、跨源重复对、丢弃原因。

### 3.2 `scripts/annotate_g2pw.py`（改入口，不改注音逻辑）

- 新增 `--input-dir data/unified --output-dir data/annotated_v2`：读本地 parquet，**跳过 `split_and_clean`**（已统一）。
- 原过滤 `cjk_total < 16` 改为 `cjk_total < 4`，否则短行在这里被全部拦掉；汉字占比≥0.65、词表覆盖≥0.96 保留。
- 输出列 `text/pinyins/source/doc_id`；分片 5 万行与 `state.json` 断点续跑沿用；不要与 v1 的 `data/annotated/` 混写。
- 耗时：v1 注 50 万行没留记录；统一池 4.57 亿字约为其 8 倍，正式跑前先用 5 万行测速。

### 3.3 `scripts/encode_dataset.py`（改）

- `--input-dir data/annotated_v2 --train-out data/v2/train.pt --val-out data/v2/val.pt`；携带 `source→row_source`、`doc_id→row_doc`。
- **切分改为文档级**：每个来源内按 `blake2b(doc_id) % 1000 < 20` 抽 2% 进 val，不再按行序切。
- 为短行放行 4 处阈值（否则短行在这里被整批淘汰）：
  - `check_text_quality`：`n < 24 → too_short` 改为 `汉字 < 4`；
  - `check_text_quality`：`too_much_punct`（标点占比 >25%）只对 `n ≥ 12` 生效（"好的。" 占比 33%）；
  - `encode_pair`：`total_len < 20 or cjk_total < 16 → short_after_encode` 改为 `cjk_total < 4`；
  - `high_fragmentation` 已有 `cjk_total ≥ 20` 守卫，不用改。
- 顺序切分保留为 `--split sequential`，兼容旧流程。

### 3.4 `scripts/train.py` / `dataset.py`（小改）

- `PinyinDataset`：`mid_ends` 的 85% 降到 ~70%，新增 13–32 字桶 ~15–20%（`--long-end-prob`），否则 `max_py_len` 加大后模型对长句仍是分布外。
- `evaluate` 增加按拼音长度分桶（1–4 / 5–8 / 9–16 / 17–32）和按来源的 SentAcc。
- 首轮不加 `--source-weights`，但 `.pt` 已带 `row_source`，后续可加。
- **`lm_head` 只算有效槽位**：现在对全部 32 个拼音槽位算 `[B,32,V]` logits 再 `.float()`，而平均只有 ~5 个有效槽位；先用 `labels != IGNORE` 的索引 gather `py_hidden` 再过 `lm_head`，算量和 fp32 转换都省 ~6 倍，显存也省。`py_len` 从 16 加到 32 后这项收益更大。
- `AdamW(fused=True)`（CUDA 支持），减少每步优化器 kernel 数。

## 4. 全量模拟结果（只读，§3 规则）

| 指标 | 数值 |
|---|---|
| 输入 | 3,849,348 行 / 499,267,068 字 |
| 输出 | **4,506,092 行 / 457,194,728 字**（保留 91.57% 字符） |
| 归一化去重删除 | 267,357 行 / 3,983 万字；其中 `mnbvc_zhihu ↔ zhihu_kol` **241,921 行** |
| 极短行丢弃（汉字 <4） | 26,536 行 / 8.7 万字 |
| 以句末标点结尾的行 | 55.6%（字幕多为半角 `,` `.` 结尾，不计入） |

| 来源 | 输出行 | 输出字符 | 行占比 | 字符占比 | 其中短行(<24) | 备注 |
|---|---:|---:|---:|---:|---:|---|
| `mnbvc_zhihu` | 1,145,091 | 152.15M | 25.4% | 33.3% | 127,327 | 18.6 万长行切分 |
| `mnbvc_subtitle` | 572,006 | 6.58M | 12.7% | 1.4% | 548,628 | 台词原样保留 |
| `hplt_zh` | 798,725 | 77.26M | 17.7% | 16.9% | 0 | |
| `mnbvc_forum` | 254,535 | 13.43M | 5.6% | 2.9% | 111,593 | |
| `industry_news` | 496,792 | 62.10M | 11.0% | 13.6% | 0 | |
| `zhihu_kol` | 439,908 | 65.11M | 9.8% | 14.2% | 0 | 55% 与 mnbvc_zhihu 重复，已去重 |
| `industry_tech` | 298,678 | 33.17M | 6.6% | 7.3% | 1 | |
| `wildchat_user` | 148,377 | 11.06M | 3.3% | 2.4% | 0 | |
| `mnbvc_blog` | 132,257 | 11.83M | 2.9% | 2.6% | 19,378 | |
| `coig_cqia` | 119,849 | 12.36M | 2.7% | 2.7% | 0 | |
| `industry_fin` | 99,874 | 12.16M | 2.2% | 2.7% | 0 | |

**短行的代价要说清楚**：不合并后 <24 字的行占全部行的 **17.9%**（字幕 12.7% + 论坛短回复 + 知乎短标题），只占 3% 的字符。按行均匀采样意味着每个 epoch 有 18% 的步在训练这些短行——它们给的是"几乎无上文 + 2–4 个音节"的样本，是输入法最常见的场景，但字幕翻译腔占比不小。如果觉得多，最简单的手段是在 `unify_corpus.py` 里给字幕设一个行数上限（比如 20 万 ≈ 4.5%），不是训练期加权。

去重数远大于语料报告里的 13.6k：报告按原始行比对，长回答没切所以对不上；统一切分后边界一致，才发现 `zhihu_kol` 有 55% 在 `mnbvc_zhihu` 里。

行长分布（全部行）：<8 字 3.5%、8–15 字 10.3%、16–23 字 4.1%、24–49 字 14.5%、50–99 字 17.6%、100–199 字 48.6%、200+ 1.4%。每行最长连续汉字段（≈一次最多能打的音节数）中位数 17；≥17 的占 54%，≥25 的占 15%——`max_py_len=32` 已覆盖 97% 的行，48 没有意义。

## 5. 采样

首轮不加权。`.pt` 带 `row_source`，第二轮如需按来源×长度分桶加权不必重新编码。

## 6. 上下文长度评估

### 两个旋钮，共用一个预算

`seq_len = max_ctx_len + 1 + max_py_len`。"只能打 16 个音节" = `max_py_len`；"上下文 96/128" = `max_ctx_len`。实测成本只由 `seq_len` 决定，与怎么分无关（seq 80 的 47/32 与 63/16 吞吐相同）。

### 推理侧（模型部署真正跑的地方）：NPU / iGPU / CPU，B=1

| 模型 | seq | ctx+1+py | NPU P50 | NPU P95 | iGPU P50 | CPU P50 |
|---|---:|---|---:|---:|---:|---:|
| v1 4L×256 | 64 | 47+1+16 | 1.17 ms | 1.84 | 0.66 | 2.19 |
| v2 6L×384 | 64 | 47+1+16 | 1.98 ms | 2.66 | 1.90 | 6.12 |
| v2 6L×384 | 80 | 47+1+32 | 2.25 ms | 2.90 | 2.07 | 7.31 |
| v2 6L×384 | 96 | 63+1+32 | 2.50 ms | 3.14 | 2.26 | 8.57 |
| v2 6L×384 | 128 | 95+1+32 | 2.84 ms | 3.37 | 2.40 | 11.03 |

只测了主干（ONNX 导出的就是 `backbone`，嵌入和 `lm_head` 在引擎侧）。读法：

- **NPU 上 seq_len 几乎不是问题**：64→128 位置翻倍，P50 只从 1.98 涨到 2.84 ms（+0.9 ms）；NPU 被调度开销主导，对位置数不敏感。v1 报告里 NPU 端到端是 5 ms，主干只占其中 1–2 ms。
- **模型变大比 seq_len 变长更贵**：4L→6L 在 NPU 上 +0.8 ms，在 CPU 上 +3.9 ms（2.19→6.12）。
- **CPU 侧接近线性**：seq 96 的主干 8.6 ms、seq 128 11 ms；v1 报告 CPU 端到端 12 ms，v2 seq 96 估计端到端 ~20 ms，仍在输入法可接受范围内，但 CPU-only 机器上 seq 128 要再想。
- iGPU（Arc 140T）和 NPU 同一量级，都比 CPU 快 3–4 倍，且都不是独显。

### 训练侧（只能跑独显，是耗电大头）

6L×384、B=256、bf16 合成微基准：seq 64 约 1,837 样本/s、seq 96 约 1,131–1,171、seq 128 约 799–841（GPU-only；按 v1 实测/合成的 1.31 倍锚定后约 2.4k / 1.5k / 1.1k 端到端）。统一池 442 万训练行 = 17.3k step/epoch：

| seq | 每 epoch | 10 epoch | 20 epoch |
|---:|---:|---:|---:|
| 64 | ≈ 31 min | ≈ 5 h | ≈ 10 h |
| 96 | ≈ 49 min | ≈ 8 h | ≈ 16 h |
| 128 | ≈ 67 min | ≈ 11 h | ≈ 22 h |

数据量是 v1 的 12 倍，10 epoch（4,400 万样本）已接近 v1 的 7,300 万样本预算，不必 20 epoch。

### 数据侧能喂多少上文

行长 ≤200、按行均匀取样：<24 字短行天然几乎没有上文；能用满 c 字上文的样本占比：≥47 字 40.9%、≥63 字 32.4%、≥79 字 25.5%、≥96 字 19.4%、≥128 字 10.3%。行长维持 200 的前提下，`max_ctx_len` 超过 ~96 的部分只有不到 20% 的样本用得到。

### 训练信号

`PinyinDataset` 现在 85% 选 2–12 字词尾，训练分布均值约 5 个有效音节；`max_py_len` 加大后长句样本比例不会自动变，必须配套 §3.4 的 `--long-end-prob`。质量增益推不出来（v1 有/无上文只差 2.3 个点），要 A/B。

### 工程影响

- 位置编码按槽位学习，v1 检查点不能 `--resume`；可选热启动拷 `tok_emb` + 主干（层数不同则只拷前 4 层），`pos_emb` 按相对 SEP 的位置映射。
- `cli_ime.py` / `export_npu.py` / `diagnose_val.py` / `eval/run_chelm.py` 都从 `cfg` 取布局；ONNX 形状变、引擎侧 `lm_head` 变成 384×7253 × py_len。
- 显存：6L×384 在 seq 128 峰值 5.0 GB，8 GB 卡放得下 B=256。

### 结论

推理侧 NPU 上三种布局差距 ≤0.9 ms，不构成约束；真正决定的是训练时长和数据能喂多少上文。**已定 96 = 63 + 1 + 32**：拼音 32 覆盖 97% 行的最长音节段，上文 +1/3 且 32% 样本能喂满；本地 49 min/epoch，云端见 §7。

## 7. 训练安排：云端

### 为什么不能本地跑

6L×384、seq 96、442 万训练行 = 17,250 step/epoch，80 epoch = 3.53 亿样本 / 138 万步。本地 5060 Laptop 按 1.5k 样本/s 估要 **65 小时**，独显风扇连续转三天，不可接受。

### 云端时长估算（未核实，开机后先跑 200 步看 `train.log` 的 samples/s）

每样本前向+反向约 7 GFLOPs（seq 96），B=256 一步 1.8 TFLOPs。本地 5060 Laptop 实测有效只有约 8 TFLOPS，这种小模型的瓶颈是算子发射、每步固定的 Python/优化器开销和小矩阵，不是峰值算力，卡越贵收益递减。按 10–25% 有效利用率估（±2 倍，开机后先跑 200 步看 `train.log` 的 samples/s 再定）：

| 卡 | 峰值 bf16 | 估计吞吐 | 80 epoch | 40 epoch |
|---|---:|---:|---:|---:|
| A10G / L4 | ~125 TFLOPS | 1.8–4.4k 样本/s | 22–54 h | 11–27 h |
| RTX 4090 | ~165 | 2.4–5.9k | 17–41 h | 8–20 h |
| L40S / A100 | ~310–360 | 4.5–13k | 8–22 h | 4–11 h |

按小时租总体在几十到一两百元量级（卡型、平台而异，未核实）。结论：**选 L40S/A100 级别**，便宜的卡省不了钱只是拖时间。提高利用率的手段：B=512–1024（seq 96 峰值 3.6 GB @B=256，显存不是问题）、`AdamW(fused=True)`、`lm_head` 只算有效拼音槽位（见 §3.4）。

### 流程

1. 本地只做代码改动和静态检查，不跑 GPU。
2. 上传：`data/clean_v2`、`data/clean_v3`（约 770 MB）+ 代码；**注音也在云端跑**，本地独显全程不开。
3. 云端依次 `unify_corpus.py` → `annotate_g2pw.py --input-dir data/unified --output-dir data/annotated_v2`（先用 5 万行测速）→ `encode_dataset.py` → 先跑 1 个 epoch 的子集 sanity（`--epochs 1`，看 loss/探针）→ 正式 80 epoch。
4. **checkpoint 体积**：6L×384 每个 161 MB，80 个 epoch 全留是 13 GB，必须加 `--keep-epochs 3`。
5. 80 epoch 用 cosine 到 80 的日程；想省算力可先跑 40 epoch（cosine 到 40）看验证曲线再决定是否加，但中途停在一个 cosine 到 80 的日程上 LR 还很高，不如一开始就定 40。
6. 下载 `best.pt` 回本地做 NPU/CPU 评测与导出。

## 8. 附：本次脚本

- `simulate_unify2.py`：§3 规则的全量只读模拟（133 秒）。
- `bench_seq_npu.py`：导出 6L×384 / 4L×256 主干为 ONNX，OpenVINO 在 NPU / CPU / GPU.0 上编译并测 P50/P95。
- `bench_seq_len.py`：合成 batch 的 GPU 训练步微基准。
- 均在临时目录，未入仓库。

## 9. 实际命令（代码已实现，2026-12-30）

对应提交：`6dcf1d3` config、`1547b45` unify、`5789779` annotate、`0aea9c7` encode、`81ad7f6` train。测试 42 个全绿；`ruff check` 仅剩 4 个预存在的 B905（`cli_ime.py`/`diagnose_val.py` 的 `zip()`）。本地 CPU 冒烟都跑过：unify dry-run、annotate 16 行、encode tiny + v1 单分片、train 600 行 1 epoch。**本地没开过独显**。

### 9.1 云端流水线

```powershell
# 0. 上传 data/clean_v2、data/clean_v3（约 770 MB）+ 仓库；uv sync
# 0.5 词表（CPU，14 秒；必须在注音之前）：通用规范汉字表 8,105 保底 + 语料高频字补到 8960，重建同音字表
uv run python -m che_lm.build_vocab --target-total 8960        # -> data/vocab.json（已生成，随仓库外 data/ 保存）
# 1. 统一（CPU，全量约 2 分钟）
uv run python scripts/unify_corpus.py                       # -> data/unified/ + stats.json
# 2. 注音（GPU）。默认 --batch-size 64（库默认只有 8，GPU 利用率低）；断了重跑同一条命令即续跑
#    两台机器分段并行：各自 --shards 范围不重叠；启动时输出目录里已有的分片也算完成，拷回来合并即可
uv run python scripts/annotate_g2pw.py --input-dir data/unified --output-dir data/annotated_v2 --limit-shards 1   # 先测 1 个分片
uv run python scripts/annotate_g2pw.py --input-dir data/unified --output-dir data/annotated_v2 --shards 2-46       # 本地
uv run python scripts/annotate_g2pw.py --input-dir data/unified --output-dir data/annotated_v2 --shards 47-90     # 云端 2080 Ti
# 3. 编码 + 文档级切分（CPU，16 workers 约 5 分钟）-> data/v2/train.pt, val.pt
uv run python scripts/encode_dataset.py --input-dir data/annotated_v2 --train-out data/v2/train.pt --val-out data/v2/val.pt
# 4. sanity：1 个 epoch 的小子集或直接 --epochs 1，看 loss 下降与探针
uv run python scripts/train.py --train-pt data/v2/train.pt --val-pt data/v2/val.pt --out-dir checkpoints/v2 --epochs 1 --keep-epochs 3
# 5. 正式：6L×384 / seq 96 已是 config 默认；long_end_prob 默认 0.15
uv run python scripts/train.py --train-pt data/v2/train.pt --val-pt data/v2/val.pt --out-dir checkpoints/v2 --epochs 80 --keep-epochs 3 --num-workers 4
```

### 9.2 实现细节与方案差异

- `CheLMConfig` 默认改为 v2（seq 96 = 63+1+32，6L×384）；`train.py` 新增 `--num-layers/--hidden-size/--num-heads/--ffn-size` 可覆盖。旧 v1 检查点由 `cli_ime`/`export_npu`/eval 从 `ckpt["config"]` 重建，不受影响。
- **词表重建（2026-12-30）**：汉字 = 《通用规范汉字表》8,105 字（`src/che_lm/resources/guifan_8105.txt`，三份独立副本逐字一致）+ 语料高频补充字 364 个（≥10 次出现）→ 共 8,469 字；加 5 特殊位、51 标点、412 音节、23 声母 = **8,960**（128 的倍数）。同音字表 = pypinyin 异读 ∪ g2pW 注音字典读音，经 `normalize_syl` 归一，与注音输出同口径：用 20 万个已注音位置回测，99.96% 的 (字, 音) 落在同音字表内，剩下 0.04% 全是 g2pW 自身的误读（暂→zhan、骤→zou 之类），由编码阶段的 `invalid_syllable` 处理。`--target-total 9088` 只多收 128 个 ≥7 次的字（多覆盖 1,032 次出现），没必要。v1 的 7,253 词表（GB2312 6,763 字）不再使用。
- 汉字识别统一为 `che_lm.vocab.is_hanzi`（基本区 + 扩展 A + 兼容区 + 扩展 B–F），`unify`/`annotate`/`encode`/`eval` 不再用 `U+4E00–9FFF` 窄区间：8,105 字表里有 77 个扩展 A 字、196 个扩展 B–F 字，窄区间会把它们当"其他符号"。字表里 7 个只以兼容码位出现的字（不了行理年郎力，pypinyin 与 g2pW 都无读音）**在 `unify` 阶段 NFKC 成规范字**（不→不，1:1 等长），注音与编码再兜底：语段含任何"无读音汉字"（`Vocab.reading_less_hanzi`）整体丢弃，原因 `no_reading_char`。重跑 unify 后 `data/unified` 已无此类字（原 93 行已转换）。
- `unify_corpus.py`：短行汉字 <4 丢弃、其余原样；>200 按句切分贪心拼 ≤200、尾部并入上一段（≤240）；归一化哈希跨源去重；`doc_id`。输出 `text/source/doc_id`。
- `annotate_g2pw.py`：`--input-dir` 走本地 parquet，跳过切段；过滤 `cjk≥4 / 汉字占比≥0.55（与 v3 来源 profile 一致）/ 词表覆盖≥0.96`；一个输入分片对应一个输出分片，`state.json` 记录已完成分片。`--cpu` 仅用于冒烟（实测 2.5 s/行，正式必须 GPU）。
- **注音吞吐（2026-12-30 本地 5060 Laptop 实测，fp32，batch 64）**：按字符约 4.7k 字/s（10 字字幕行 600 行/s，100 字行 48 行/s，190 字行 24 行/s），耗时 96% 在 BERT 前向（按多音字逐个查询，每个 32 字窗口），Python 开销可忽略；GPU 只有 ~50 W（2 GHz），batch 128 不再提速。全池 4.57 亿字 ≈ **26–27 小时**，每个 5 万行分片 3–6 分钟，可随时中断续跑，也可把 `data/annotated_v2/` 连 `state.json` 上传到云机接着跑。fp16 试过：只快 1.36 倍，且 1.55% 读音改变（景→ba 一类明显错误），**不采用**；TensorRT 库未安装。
- `encode_dataset.py`：`--split doc`（默认）按 `doc_id` 低 32 位模 1000 < 20 切 2% 验证集；短行放行 4 处阈值（`too_short→汉字<4`、`too_much_punct` 仅 `n≥12`、`short_after_encode→汉字<4`、换行计入句读）；`.pt` 新增 `row_source/row_doc/source_names`，兼容无 source/doc_id 的旧注音分片。
- `PinyinDataset`：`long_end_prob`（默认 0.15）在训练集优先选 13–32 字整句完整词尾；返回 4 元组（多了 `source_id`）。
- 训练 loss 改走 `CheLMLoss.forward_hidden`：先按有效槽位 gather 主干输出再过 `lm_head`，与原路径逐值等价（有单测），`py_len` 32 时省约 6 倍 lm_head 算量。`AdamW(fused=True)` 在 CUDA 上默认开启。
- 评估新增按拼音长度分桶（1–4 / 5–8 / 9–16 / 17–32）与按来源的 SentAcc，写进 `metrics.jsonl` 与 TensorBoard。
- `train.py --device cpu` 可在本地不开独显跑冒烟。
- checkpoint 每个 161 MB，**务必 `--keep-epochs 3`**。

### 9.3 AutoDL 布局（网盘存正本与输出，本地盘放训练数据）

`/root/autodl-fs` 是网络盘：关机/重置都在、网页能操作，但并发读慢。分工：**正本 + 所有输出放网盘；encode 的输入副本和 `.pt` 放本地盘**（`/root/autodl-tmp` 数据盘或系统盘，都是本地 SSD；`.pt` 几分钟可重生成，丢了不心疼）。训练只在启动时把 2.3 GB `.pt` 读进内存，之后不碰盘；检查点每 epoch 写 161 MB 到网盘。

```bash
source /etc/network_turbo                                  # github / huggingface 加速
git clone https://github.com/CheIME/che_lm.git /root/che_lm && cd /root/che_lm
mkdir -p /root/autodl-fs/che_lm/data /root/autodl-fs/che_lm/checkpoints
LOCAL=/root/autodl-tmp/che_lm                               # 没有 autodl-tmp 就用 /root/che_lm_local
mkdir -p $LOCAL/data/v2
ln -s /root/autodl-fs/che_lm/G2PWModel G2PWModel             # 启动时读一次 635 MB，网盘够用
ln -s /root/autodl-fs/che_lm/data/vocab.json data/vocab.json
ln -s /root/autodl-fs/che_lm/data/unified data/unified       # 注音输入：每片一次顺序读 8 MB
ln -s /root/autodl-fs/che_lm/data/annotated_v2 data/annotated_v2   # 注音输出直接落网盘
ln -s /root/autodl-fs/che_lm/checkpoints checkpoints
curl -LsSf https://astral.sh/uv/install.sh | sh && uv sync
uv run python scripts/annotate_g2pw.py --smoke-only        # 必须是 CUDA (GPU)
tmux new -s ann
TQDM_DISABLE=1 uv run python scripts/annotate_g2pw.py --input-dir data/unified --output-dir data/annotated_v2 --shards 25-90 2>&1 | tee -a /root/autodl-fs/che_lm/ann.log

# 注音齐了（本地 3-24 片也传到网盘 annotated_v2/）：复制到本地盘再 encode，.pt 写本地
cp -r /root/autodl-fs/che_lm/data/annotated_v2 $LOCAL/data/
uv run python scripts/encode_dataset.py --input-dir $LOCAL/data/annotated_v2 --train-out $LOCAL/data/v2/train.pt --val-out $LOCAL/data/v2/val.pt
cp $LOCAL/data/v2/*.pt /root/autodl-fs/che_lm/data/v2/      # 可选：网盘留一份，重置实例后不用重 encode
uv run python scripts/train.py --train-pt $LOCAL/data/v2/train.pt --val-pt $LOCAL/data/v2/val.pt --out-dir checkpoints/v2 --epochs 80 --keep-epochs 3 --num-workers 8 2>&1 | tee -a /root/autodl-fs/che_lm/train.log
```

注意 `data/` 目录本身是仓库里的真实目录（.gitignore 已忽略），只对子项做软链接；仓库里不要再 `ln -s ... data` 整目录。本地用控制台登录指令里的端口上传：`scp -rP <port> G2PWModel root@<host>:/root/autodl-fs/che_lm/`、`scp -rP <port> data/unified data/vocab.json root@<host>:/root/autodl-fs/che_lm/data/`。
