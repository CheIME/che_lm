# che_lm 相关工作阅读清单（2026-12-30）

共 **68** 篇，已与 [paper/references.bib](../paper/references.bib)（23 条）去重。
元数据来源：arXiv API、ACL Anthology 官方 .bib、CVF / PMLR / ACM 官方页。会议信息仅在上述来源明确给出时填写；arXiv 预印本按 `arXiv preprint` 记录。

两个组织轴：**第一部分按来源学科**（7 个主题，每篇一个），**第二部分按迁移去向**（8 个工程组件，每篇可落多个）。工程项目按第二部分消费文献；第一部分用于写相关工作。

导入 Zotero：`文件 → 导入` 选择同目录下的 `zotero_import_2026-12-30.ris`（或 `.bib`）。预印本以 **Manuscript** 类型导入（Zotero 可批量改为 Preprint）。每条都带标签 `che_lm`、`theme:*`、`component:*`、`priority:*`。

优先级：★★ 直接撞题，必须正面引用并对比；● 核心阅读；○ 扩展阅读。

## 按迁移去向（工程组件）

| 组件 | 篇数 | 其中 ★★ |
| --- | --- | --- |
| V1 非自回归模型 / 音节约束输出头 | 11 | 0 |
| CPU Draft：词库 / 三元 LM / 切分 | 11 | 2 |
| NPU Verify：投机解码 / 树验证 / 因果打分 | 22 | 6 |
| 部署：INT8 QAT / OpenVINO 静态图 / CPU–NPU 切分 | 16 | 5 |
| 个性化：kNN-LM / 对比记忆 / logit 调制 | 9 | 3 |
| 输入法系统工程：TSF/IPC/异步交互/产品纠错 | 6 | 3 |
| 数据与评测：基准 / 输入噪声 / 注音 / 打字日志 | 4 | 0 |
| 小模型与蒸馏：架构 / 预训练 / 热启动 | 8 | 0 |

### V1 非自回归模型 / 音节约束输出头

| | 论文 | 来源主题 | 年份 | 要迁移的点 |
| --- | --- | --- | --- | --- |
| ● | [Chinese Spelling Correction: A Comprehensive Survey of Progress, Challenges, and Opportunities](https://arxiv.org/abs/2502.11508) | B | 2025 | CSC 综述（2025）：错误主要来源于拼音输入法同音字。理解同音消歧任务谱系的入口。 |
| ● | [Exploring Conditional Variational Mechanism to Pinyin Input Method for Addressing One-to-Many Mappings in Low-Resource Scenarios](https://aclanthology.org/2024.acl-short.56/) | A | 2024 | ACL 2024 短文：条件变分机制 CV-IME，≤32MB / ≤30ms 的端侧 PinyinIME 约束，PD 基准（全拼/简拼，9 键/26 键）。与 V1 的 NAR 候选生成 + 低资源约束直接可比。 |
| ● | [A Survey on Non-Autoregressive Generation for Neural Machine Translation and Beyond](https://arxiv.org/abs/2204.09269) | C | 2022 | NAR 生成综述：理解 V1 条件独立缺陷与迭代精化路线的框架。 |
| ● | [Spelling Error Correction with Soft-Masked BERT](https://arxiv.org/abs/2005.07421) | B | 2020 | ACL 2020：Soft-Masked BERT（检测网络软掩码纠正网络）。专利 CN115437511A 用它做拼音→汉字；其『检测-纠正』双头思路可迁移到音节子集打分。 |
| ● | [Mask-Predict: Parallel Decoding of Conditional Masked Language Models](https://arxiv.org/abs/1904.09324) | C | 2019 | EMNLP 2019：Mask-Predict，迭代掩码-重预测的并行解码，可作为 V1 多轮精化的替代方案。 |
| ● | [Understanding Knowledge Distillation in Non-autoregressive Machine Translation](https://arxiv.org/abs/1911.02727) | C | 2019 | ICLR 2020：解释为何 NAR 依赖蒸馏（降低数据复杂度）。V1 用 AR 教师蒸馏时的依据。 |
| ● | [Non-Autoregressive Neural Machine Translation](https://arxiv.org/abs/1711.02281) | C | 2017 | ICLR 2018：非自回归 NMT 奠基文（知识蒸馏 + 长度预测）。V1 的理论源头。 |
| ○ | [Read, Listen, and See: Leveraging Multimodal Information Helps Chinese Spell Checking](https://aclanthology.org/2021.findings-acl.64/) | B | 2021 | ACL Findings 2021：ReaLiSe，融合字音/字形多模态信息的 CSC。音节嵌入如何与字嵌入联合训练的参考。 |
| ○ | [PLOME: Pre-training with Misspelled Knowledge for Chinese Spelling Correction](https://aclanthology.org/2021.acl-long.233/) | B | 2021 | ACL 2021：PLOME，用拼错知识（字音/字形混淆）做预训练。同音子集监督信号的预训练化思路。 |
| ○ | [FASPell: A Fast, Adaptable, Simple, Powerful Chinese Spell Checker Based On DAE-Decoder Paradigm](https://aclanthology.org/D19-5522/) | B | 2019 | W-NUT 2019：FASPell，DAE + 置信度-相似度解码器，不用混淆集。同音/形近候选过滤的经典做法。 |
| ○ | [Levenshtein Transformer](https://arxiv.org/abs/1905.11006) | C | 2019 | NeurIPS 2019：Levenshtein Transformer，插入/删除式部分自回归精化。 |

### CPU Draft：词库 / 三元 LM / 切分

| | 论文 | 来源主题 | 年份 | 要迁移的点 |
| --- | --- | --- | --- | --- |
| ★★ | [GUIDE: Generative Unsupervised Chinese Query Correction via Phonetic and Visual Shared-ID Encoding](https://arxiv.org/abs/2608.25343) | A | 2026 | EMNLP 2026 Industry：生产环境输入法查询纠错（GUIDE），音形共享 ID 的生成式无监督方案，含在线 A/B。输入法产品侧纠错的最新产业基线。 |
| ★★ | [REST: Retrieval-Based Speculative Decoding](https://arxiv.org/abs/2311.08252) | D | 2023 | NAACL 2024：REST，用检索（近似后缀匹配）构造草稿 Trie 再验证——与『CPU n-gram/检索草稿 → NPU 验证』同构。 |
| ● | [Low-Bit N-Gram Embeddings for Language Models](https://arxiv.org/abs/2610.31646) | G | 2026 | 低比特 n-gram 嵌入表（2026-10）：哈希 n-gram 表压缩到 1–2 bit 仍保留大部分收益。若引入哈希记忆表时的压缩参考。 |
| ● | [Neural Search Space in Gboard Decoder](https://arxiv.org/abs/2410.15575) | A | 2024 | EMNLP 2024 Industry：Gboard 解码器把 NN-LM 输出在运行时转成 FST 搜索空间（Neural Search Space）。产业界的『神经 LM + lattice 搜索』范式，对应 docs/01 的 N-gram Beam Search 重排设计。 |
| ● | [Ouroboros: Generating Longer Drafts Phrase by Phrase for Faster Speculative Decoding](https://arxiv.org/abs/2402.13720) | D | 2024 | EMNLP 2024：Ouroboros，短语级起草 + 目标模型复审短语池。词级草稿的思路来源。 |
| ● | [An Empirical Study of Smoothing Techniques for Language Modeling](https://aclanthology.org/P96-1041/) | G | 1996 | ACL 1996：平滑技术实证研究（含 Kneser-Ney）。CPU 侧三元 Draft 的平滑与回退设计依据。 |
| ○ | [HeadStart: Verifier-Guided Parallel Drafting for Speculative Decoding](https://arxiv.org/abs/2612.06227) | E | 2026 | HeadStart：验证器引导的并行起草。 |
| ○ | [FASPell: A Fast, Adaptable, Simple, Powerful Chinese Spell Checker Based On DAE-Decoder Paradigm](https://aclanthology.org/D19-5522/) | B | 2019 | W-NUT 2019：FASPell，DAE + 置信度-相似度解码器，不用混淆集。同音/形近候选过滤的经典做法。 |
| ○ | [KNPTC: Knowledge and Neural Machine Translation Powered Chinese Pinyin Typo Correction](https://arxiv.org/abs/1805.00741) | A | 2018 | KNPTC：知识 + NMT 的中文拼音打字纠错，含模糊音/切分噪声建模，可参考其噪声注入策略。 |
| ○ | [Tracing a Loose Wordhood for Chinese Input Method Engine](https://arxiv.org/abs/1712.04158) | A | 2017 | 为输入法定义『松散词界』（loose wordhood）以缓解词组割裂——对应 docs/01 第四.1 节的『词组割裂』问题。 |
| ○ | [Beam Search Strategies for Neural Machine Translation](https://arxiv.org/abs/1702.01806) | C | 2017 | Beam Search 策略实证（长度惩罚、覆盖）。CPU 侧 Beam=6~8 重排时的调参依据。 |

### NPU Verify：投机解码 / 树验证 / 因果打分

| | 论文 | 来源主题 | 年份 | 要迁移的点 |
| --- | --- | --- | --- | --- |
| ★★ | [Sub-Millisecond Causal Transformer Reranking for Mobile Pinyin Input](https://arxiv.org/abs/2612.23074) | A | 2026 | 直接撞题：候选池 + 因果字级 LM 重排，INT8 mmap，每字一次量化行点积替代全词表 softmax，0.14ms/键。与 docs/01 的 CPU 切片打分、docs/03 的 Verify 路线 A 几乎同题（差异：ARM NEON、无 NPU）。 |
| ★★ | [Tree Speculative Decoding with In-Call KV Repair on a Commercial Static-Graph NPU](https://arxiv.org/abs/2611.35587) | E | 2026 | 2026-11：在商用静态图 NPU 上做树状投机解码 + 调用内 KV 修复。与 docs/03『静态图 Tree-Mask 单次并行验证』直接撞题，必须正面引用。 |
| ★★ | [PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs](https://arxiv.org/abs/2612.40521) | E | 2026 | 2026-12：PlateauTree，按硬件 tile 对齐的草稿树投机解码（昇腾 NPU）。草稿树形状与 NPU 计算单元对齐——与 L=128 静态布局设计同题。 |
| ★★ | [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858) | D | 2024 | EMNLP 2024：EAGLE-2，上下文感知的动态草稿树——与 docs/03 的静态 Tree-Mask 多候选并行验证思路直接相关。 |
| ★★ | [SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification](https://arxiv.org/abs/2305.09781) | D | 2023 | ASPLOS 2024：SpecInfer，小模型草稿组成 token 树、一次前向树状验证。docs/03 的 Tree-Mask 验证机制源头。 |
| ★★ | [REST: Retrieval-Based Speculative Decoding](https://arxiv.org/abs/2311.08252) | D | 2023 | NAACL 2024：REST，用检索（近似后缀匹配）构造草稿 Trie 再验证——与『CPU n-gram/检索草稿 → NPU 验证』同构。 |
| ● | [AttnInput: Advancing Context-Aware Pinyin Input with Efficient Language Model Integration](https://openreview.net/pdf?id=Q3ypqU89Js) | A | 2026 | OpenReview 预印本（Q3ypqU89Js）：AttnInput，用参数高效侧网络把拼音特征接入 LM 推理做上下文感知拼音输入，含约束训练/推理保证音节对齐。与 docs/03 路线 B / 侧网络思路相关。作者与发表状态未核实。 |
| ● | [Glimpse: Exploiting Draft Attention for Bandwidth-Efficient Verification in Mobile Edge Speculative Decoding](https://arxiv.org/abs/2611.39994) | E | 2026 | HPCA 2027：Glimpse，复用草稿阶段注意力做带宽高效验证（移动边缘投机解码）。 |
| ● | [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077) | D | 2024 | EAGLE：在特征层（倒数第二层）做自回归外推起草。Verify 隐状态复用的理论基础。 |
| ● | [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) | D | 2024 | Medusa：多解码头 + 树状注意力，无需独立草稿模型。 |
| ● | [Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](https://arxiv.org/abs/2402.02057) | D | 2024 | ICML 2024：Lookahead Decoding，无草稿模型、无数据存储的精确并行解码。 |
| ● | [Ouroboros: Generating Longer Drafts Phrase by Phrase for Faster Speculative Decoding](https://arxiv.org/abs/2402.13720) | D | 2024 | EMNLP 2024：Ouroboros，短语级起草 + 目标模型复审短语池。词级草稿的思路来源。 |
| ● | [Exploring and Adapting Chinese GPT to Pinyin Input Method](https://arxiv.org/abs/2203.00249) | A | 2022 | ACL 2022：把中文 GPT 改造为拼音输入法（PinyinGPT），系统研究冻结/微调、拼接入方式的精度-延迟权衡。自回归 Verify LM（docs/03 路线 A）最直接的中文先例。 |
| ○ | [LOON: Efficient Self-Speculative Decoding for Looped Language Models on Mobile NPUs](https://arxiv.org/abs/2612.05572) | E | 2026 | LOON：移动 NPU 上循环语言模型的自投机解码。 |
| ○ | [Pando: Noise-Coupled Parallel Draft Trees for Efficient Edge Speculative Decoding](https://arxiv.org/abs/2611.32269) | E | 2026 | Pando：噪声耦合并行草稿树用于边缘投机解码。 |
| ○ | [How Far Can Draft Trees Go? Establishing and Approaching the Throughput Oracle in Speculative Decoding](https://arxiv.org/abs/2612.18604) | E | 2026 | AAAI 2027：草稿树吞吐上界（oracle）分析。评估 K 条候选并行验证收益时的理论参照。 |
| ○ | [HeadStart: Verifier-Guided Parallel Drafting for Speculative Decoding](https://arxiv.org/abs/2612.06227) | E | 2026 | HeadStart：验证器引导的并行起草。 |
| ○ | [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840) | D | 2025 | EAGLE-3：放弃特征预测、直接做 token 预测 + 训练时测试扩展。 |
| ○ | [Speculative Decoding and Beyond: An In-Depth Survey of Techniques](https://arxiv.org/abs/2502.19732) | D | 2025 | 投机解码与生成精化框架综述（n-gram 草稿到草稿模型、单次/迭代验证）。 |
| ○ | [SpecEdge: Scalable Edge-Assisted Serving Framework for Interactive LLMs](https://arxiv.org/abs/2505.17052) | D | 2025 | SpecEdge：边缘起草、云端验证的解耦式投机服务框架（与本机 CPU+NPU 异构同构但跨设备）。 |
| ○ | [Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding](https://arxiv.org/abs/2309.08168) | D | 2023 | ACL 2024：Draft & Verify，跳层自投机解码，无需辅助模型。 |
| ○ | [Beam Search Strategies for Neural Machine Translation](https://arxiv.org/abs/1702.01806) | C | 2017 | Beam Search 策略实证（长度惩罚、覆盖）。CPU 侧 Beam=6~8 重排时的调参依据。 |

### 部署：INT8 QAT / OpenVINO 静态图 / CPU–NPU 切分

| | 论文 | 来源主题 | 年份 | 要迁移的点 |
| --- | --- | --- | --- | --- |
| ★★ | [Sub-Millisecond Causal Transformer Reranking for Mobile Pinyin Input](https://arxiv.org/abs/2612.23074) | A | 2026 | 直接撞题：候选池 + 因果字级 LM 重排，INT8 mmap，每字一次量化行点积替代全词表 softmax，0.14ms/键。与 docs/01 的 CPU 切片打分、docs/03 的 Verify 路线 A 几乎同题（差异：ARM NEON、无 NPU）。 |
| ★★ | [Tree Speculative Decoding with In-Call KV Repair on a Commercial Static-Graph NPU](https://arxiv.org/abs/2611.35587) | E | 2026 | 2026-11：在商用静态图 NPU 上做树状投机解码 + 调用内 KV 修复。与 docs/03『静态图 Tree-Mask 单次并行验证』直接撞题，必须正面引用。 |
| ★★ | [PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs](https://arxiv.org/abs/2612.40521) | E | 2026 | 2026-12：PlateauTree，按硬件 tile 对齐的草稿树投机解码（昇腾 NPU）。草稿树形状与 NPU 计算单元对齐——与 L=128 静态布局设计同题。 |
| ★★ | [BIDENT: Heterogeneous Operator-level Mapping for Efficient Edge Inference](https://arxiv.org/abs/2606.05271) | F | 2026 | BIDENT（2026-06）：Intel Core Ultra（Lunar Lake）上 CPU/iGPU/NPU 算子级异构映射，OpenVINO + NNCF INT8。与 docs/01『CPU 算两端、NPU 算主干』在同一硬件栈上撞题，需引用并说明差异。 |
| ★★ | [Accelerating Mobile Language Model via Speculative Decoding and NPU-Coordinated Execution](https://arxiv.org/abs/2510.15312) | E | 2025 | sd.npu：商用手机 NPU 上的投机解码 + 流水线 chunked prefill（面向端侧 RAG）。『把空闲 NPU 周期转化为有效 token 吞吐』与 docs/03 的功耗/利用率论证同题。 |
| ● | [Fast On-device LLM Inference with NPUs](https://arxiv.org/abs/2407.05858) | F | 2024 | mllm-NPU：首个利用端侧 NPU 卸载的 LLM 推理系统，提示/模型三级重构以适配静态图。与 docs/01 三段式切分（CPU 嵌入 + NPU 主干 + CPU 输出头）的动机一致。 |
| ● | [A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295) | F | 2021 | Qualcomm 量化白皮书：PTQ/QAT 流水线与 8-bit 实践。docs/01『BF16 + 尾段 QAT』配方的直接参考。 |
| ● | [Learned Step Size Quantization](https://arxiv.org/abs/1902.08153) | F | 2019 | ICLR 2020：LSQ，可学习的量化步长。尾段 QAT 调参（尤其输出头）的依据。 |
| ● | [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877) | F | 2017 | CVPR 2018：整数-only 推理 + QAT 训练流程（STE 雏形）。INT8 QAT 的起点。 |
| ○ | [LoopTransX: Lossless Acceleration of Looped Transformer Decoding on Mobile NPUs](https://arxiv.org/abs/2612.08874) | E | 2026 | LoopTransX：移动 NPU 上循环 Transformer 的无损加速。 |
| ○ | [LOON: Efficient Self-Speculative Decoding for Looped Language Models on Mobile NPUs](https://arxiv.org/abs/2612.05572) | E | 2026 | LOON：移动 NPU 上循环语言模型的自投机解码。 |
| ○ | [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits](https://arxiv.org/abs/2402.17764) | F | 2024 | BitNet b1.58：三值权重。docs/01『为何不上 INT2』论证的对照对象。 |
| ○ | [PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU](https://arxiv.org/abs/2312.12456) | F | 2023 | SOSP 2024：PowerInfer，激活稀疏驱动的 CPU/GPU 协同推理。 |
| ○ | [LLM in a flash: Efficient Large Language Model Inference with Limited Memory](https://arxiv.org/abs/2312.11514) | F | 2023 | ACL 2024：LLM in a flash，闪存按需加载推理。 |
| ○ | [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438) | F | 2022 | ICML 2023：SmoothQuant，激活离群值迁移到权重以做 W8A8。规避 NPU INT8 掉点的对照方法。 |
| ○ | [A Survey of Quantization Methods for Efficient Neural Network Inference](https://arxiv.org/abs/2103.13630) | F | 2021 | 量化方法综述（书章）。 |

### 个性化：kNN-LM / 对比记忆 / logit 调制

| | 论文 | 来源主题 | 年份 | 要迁移的点 |
| --- | --- | --- | --- | --- |
| ★★ | [HUOZIIME: An On-Device LLM-enhanced Input Method for Deep Personalization](https://arxiv.org/abs/2604.14159) | A | 2026 | 端侧 LLM 驱动的个人化输入法 HUOZIIME：后训练注入个性化数据 + 本地向量记忆库（Retrieval@4）。与 docs/04 的个人记忆库、docs/01 的动态学习目标重叠，需正面对比。 |
| ★★ | [Rethinking Personalized Generation: Test-Time Alignment via Factorized Ranking Models](https://arxiv.org/abs/2609.35695) | G | 2026 | NeurIPS 2026：用分解排序模型做测试时对齐，把隐藏空间方向投影到词表做 steering——与 docs/04 的『优势偏置投影到音节子集』同属 logit 空间测试时适配，需对比。 |
| ★★ | [Cautious Context Steering for Language Model Personalization](https://arxiv.org/abs/2608.05813) | G | 2026 | Cautious Context Steering（2026-08）：按历史条件 LM 相对基线的优势 A_t 决定在哪些位置、以多强 steering——与 docs/04 的『仅在正负候选分歧的首个字位写入』+ 硬截断信任域高度同构。 |
| ● | [Low-Bit N-Gram Embeddings for Language Models](https://arxiv.org/abs/2610.31646) | G | 2026 | 低比特 n-gram 嵌入表（2026-10）：哈希 n-gram 表压缩到 1–2 bit 仍保留大部分收益。若引入哈希记忆表时的压缩参考。 |
| ● | [Generative Input: Towards Next-Generation Input Methods Paradigm](https://arxiv.org/abs/2311.01166) | A | 2023 | 『Generative Input』范式：不假设拼音正确、利用用户反馈做个性化。与 docs/04 的反馈驱动个性化目标一致。 |
| ● | [Stay on topic with Classifier-Free Guidance](https://arxiv.org/abs/2306.17806) | G | 2023 | Classifier-Free Guidance 用于纯语言建模的推理时技术。logit 空间加性调制的最简形式之一。 |
| ○ | [Personalization of Large Language Models: A Survey](https://arxiv.org/abs/2411.00027) | G | 2024 | 个性化 LLM 综述（TMLR）：术语与分类，写相关工作时的框架。 |
| ○ | [Federated Learning for Mobile Keyboard Prediction](https://arxiv.org/abs/1811.03604) | A | 2018 | Gboard 联邦学习键盘预测（RNN LM，FederatedAveraging）。端侧个性化学习的产业起点。 |
| ○ | [Applied Federated Learning: Improving Google Keyboard Query Suggestions](https://arxiv.org/abs/1812.02903) | A | 2018 | Applied Federated Learning：Gboard 查询建议的联邦学习落地经验。 |

### 输入法系统工程：TSF/IPC/异步交互/产品纠错

| | 论文 | 来源主题 | 年份 | 要迁移的点 |
| --- | --- | --- | --- | --- |
| ★★ | [HUOZIIME: An On-Device LLM-enhanced Input Method for Deep Personalization](https://arxiv.org/abs/2604.14159) | A | 2026 | 端侧 LLM 驱动的个人化输入法 HUOZIIME：后训练注入个性化数据 + 本地向量记忆库（Retrieval@4）。与 docs/04 的个人记忆库、docs/01 的动态学习目标重叠，需正面对比。 |
| ★★ | [GUIDE: Generative Unsupervised Chinese Query Correction via Phonetic and Visual Shared-ID Encoding](https://arxiv.org/abs/2608.25343) | A | 2026 | EMNLP 2026 Industry：生产环境输入法查询纠错（GUIDE），音形共享 ID 的生成式无监督方案，含在线 A/B。输入法产品侧纠错的最新产业基线。 |
| ★★ | [Accelerating Mobile Language Model via Speculative Decoding and NPU-Coordinated Execution](https://arxiv.org/abs/2510.15312) | E | 2025 | sd.npu：商用手机 NPU 上的投机解码 + 流水线 chunked prefill（面向端侧 RAG）。『把空闲 NPU 周期转化为有效 token 吞吐』与 docs/03 的功耗/利用率论证同题。 |
| ● | [Neural Search Space in Gboard Decoder](https://arxiv.org/abs/2410.15575) | A | 2024 | EMNLP 2024 Industry：Gboard 解码器把 NN-LM 输出在运行时转成 FST 搜索空间（Neural Search Space）。产业界的『神经 LM + lattice 搜索』范式，对应 docs/01 的 N-gram Beam Search 重排设计。 |
| ● | [Generative Input: Towards Next-Generation Input Methods Paradigm](https://arxiv.org/abs/2311.01166) | A | 2023 | 『Generative Input』范式：不假设拼音正确、利用用户反馈做个性化。与 docs/04 的反馈驱动个性化目标一致。 |
| ○ | [SpecEdge: Scalable Edge-Assisted Serving Framework for Interactive LLMs](https://arxiv.org/abs/2505.17052) | D | 2025 | SpecEdge：边缘起草、云端验证的解耦式投机服务框架（与本机 CPU+NPU 异构同构但跨设备）。 |

### 数据与评测：基准 / 输入噪声 / 注音 / 打字日志

| | 论文 | 来源主题 | 年份 | 要迁移的点 |
| --- | --- | --- | --- | --- |
| ● | [Exploring Conditional Variational Mechanism to Pinyin Input Method for Addressing One-to-Many Mappings in Low-Resource Scenarios](https://aclanthology.org/2024.acl-short.56/) | A | 2024 | ACL 2024 短文：条件变分机制 CV-IME，≤32MB / ≤30ms 的端侧 PinyinIME 约束，PD 基准（全拼/简拼，9 键/26 键）。与 V1 的 NAR 候选生成 + 低资源约束直接可比。 |
| ● | [g2pW: A Conditional Weighted Softmax BERT for Polyphone Disambiguation in Mandarin](https://arxiv.org/abs/2203.10430) | B | 2022 | Interspeech 2022：g2pW，条件加权 softmax BERT 做多音字消歧——docs/01 指定的离线注音工具，必引。 |
| ○ | [READIN: A Chinese Multi-Task Benchmark with Realistic and Diverse Input Noises](https://arxiv.org/abs/2302.07324) | A | 2023 | ACL 2023：READIN，带真实输入噪声（拼音/语音/OCR）的中文多任务基准，可用于鲁棒性评测。 |
| ○ | [KNPTC: Knowledge and Neural Machine Translation Powered Chinese Pinyin Typo Correction](https://arxiv.org/abs/1805.00741) | A | 2018 | KNPTC：知识 + NMT 的中文拼音打字纠错，含模糊音/切分噪声建模，可参考其噪声注入策略。 |

### 小模型与蒸馏：架构 / 预训练 / 热启动

| | 论文 | 来源主题 | 年份 | 要迁移的点 |
| --- | --- | --- | --- | --- |
| ● | [AttnInput: Advancing Context-Aware Pinyin Input with Efficient Language Model Integration](https://openreview.net/pdf?id=Q3ypqU89Js) | A | 2026 | OpenReview 预印本（Q3ypqU89Js）：AttnInput，用参数高效侧网络把拼音特征接入 LM 推理做上下文感知拼音输入，含约束训练/推理保证音节对齐。与 docs/03 路线 B / 侧网络思路相关。作者与发表状态未核实。 |
| ● | [MiniRBT: A Two-stage Distilled Small Chinese Pre-trained Model](https://arxiv.org/abs/2304.00717) | F | 2023 | MiniRBT：两阶段蒸馏的小中文预训练模型——docs/01 指定的 V1/V2 热启动权重，必引。 |
| ● | [ChineseBERT: Chinese Pretraining Enhanced by Glyph and Pinyin Information](https://arxiv.org/abs/2106.16038) | B | 2021 | ACL 2021：ChineseBERT，把字形与拼音嵌入融合进预训练。V2 热启动候选（若要拼音感知初始化）。 |
| ○ | [MobileLLM-R2: Advancing On-Device Language Models from Reasoning to Agents](https://arxiv.org/abs/2611.39870) | F | 2026 | MobileLLM-R2：从推理到 Agent 的端侧小模型全链路训练配方（2026-11）。 |
| ○ | [MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases](https://arxiv.org/abs/2402.14905) | F | 2024 | ICML 2024：MobileLLM，深窄架构 + 嵌入共享。端侧亚十亿模型的架构经验。 |
| ○ | [MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies](https://arxiv.org/abs/2404.06395) | F | 2024 | MiniCPM：小模型可扩展训练策略（WSD 学习率）。V2 训练调度参考。 |
| ○ | [MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers](https://arxiv.org/abs/2002.10957) | F | 2020 | MiniLM：深层自注意力蒸馏。 |
| ○ | [TinyBERT: Distilling BERT for Natural Language Understanding](https://arxiv.org/abs/1909.10351) | F | 2019 | Findings EMNLP 2020：TinyBERT，两阶段 Transformer 蒸馏。 |

## 按来源学科（主题）

## A. 拼音输入法 / 端侧 IME（13）

| | 论文 | 年份 / 出处 | 与本项目的关联 |
| --- | --- | --- | --- |
| ★★ | [Sub-Millisecond Causal Transformer Reranking for Mobile Pinyin Input](https://arxiv.org/abs/2612.23074) | 2026 · arXiv preprint | 直接撞题：候选池 + 因果字级 LM 重排，INT8 mmap，每字一次量化行点积替代全词表 softmax，0.14ms/键。与 docs/01 的 CPU 切片打分、docs/03 的 Verify 路线 A 几乎同题（差异：ARM NEON、无 NPU）。 |
| ★★ | [HUOZIIME: An On-Device LLM-enhanced Input Method for Deep Personalization](https://arxiv.org/abs/2604.14159) | 2026 · arXiv preprint | 端侧 LLM 驱动的个人化输入法 HUOZIIME：后训练注入个性化数据 + 本地向量记忆库（Retrieval@4）。与 docs/04 的个人记忆库、docs/01 的动态学习目标重叠，需正面对比。 |
| ★★ | [GUIDE: Generative Unsupervised Chinese Query Correction via Phonetic and Visual Shared-ID Encoding](https://arxiv.org/abs/2608.25343) | 2026 · 2026 EMNLP: Industry Track | EMNLP 2026 Industry：生产环境输入法查询纠错（GUIDE），音形共享 ID 的生成式无监督方案，含在线 A/B。输入法产品侧纠错的最新产业基线。 |
| ● | [AttnInput: Advancing Context-Aware Pinyin Input with Efficient Language Model Integration](https://openreview.net/pdf?id=Q3ypqU89Js) | 2026 · OpenReview submission (venue unverified) | OpenReview 预印本（Q3ypqU89Js）：AttnInput，用参数高效侧网络把拼音特征接入 LM 推理做上下文感知拼音输入，含约束训练/推理保证音节对齐。与 docs/03 路线 B / 侧网络思路相关。作者与发表状态未核实。 |
| ● | [Exploring Conditional Variational Mechanism to Pinyin Input Method for Addressing One-to-Many Mappings in Low-Resource Scenarios](https://aclanthology.org/2024.acl-short.56/) | 2024 · 62nd ACL (short) | ACL 2024 短文：条件变分机制 CV-IME，≤32MB / ≤30ms 的端侧 PinyinIME 约束，PD 基准（全拼/简拼，9 键/26 键）。与 V1 的 NAR 候选生成 + 低资源约束直接可比。 |
| ● | [Neural Search Space in Gboard Decoder](https://arxiv.org/abs/2410.15575) | 2024 · 2024 EMNLP: Industry Track | EMNLP 2024 Industry：Gboard 解码器把 NN-LM 输出在运行时转成 FST 搜索空间（Neural Search Space）。产业界的『神经 LM + lattice 搜索』范式，对应 docs/01 的 N-gram Beam Search 重排设计。 |
| ● | [Generative Input: Towards Next-Generation Input Methods Paradigm](https://arxiv.org/abs/2311.01166) | 2023 · arXiv preprint | 『Generative Input』范式：不假设拼音正确、利用用户反馈做个性化。与 docs/04 的反馈驱动个性化目标一致。 |
| ● | [Exploring and Adapting Chinese GPT to Pinyin Input Method](https://arxiv.org/abs/2203.00249) | 2022 · 60th ACL | ACL 2022：把中文 GPT 改造为拼音输入法（PinyinGPT），系统研究冻结/微调、拼接入方式的精度-延迟权衡。自回归 Verify LM（docs/03 路线 A）最直接的中文先例。 |
| ○ | [READIN: A Chinese Multi-Task Benchmark with Realistic and Diverse Input Noises](https://arxiv.org/abs/2302.07324) | 2023 · 61st ACL | ACL 2023：READIN，带真实输入噪声（拼音/语音/OCR）的中文多任务基准，可用于鲁棒性评测。 |
| ○ | [KNPTC: Knowledge and Neural Machine Translation Powered Chinese Pinyin Typo Correction](https://arxiv.org/abs/1805.00741) | 2018 · arXiv preprint | KNPTC：知识 + NMT 的中文拼音打字纠错，含模糊音/切分噪声建模，可参考其噪声注入策略。 |
| ○ | [Federated Learning for Mobile Keyboard Prediction](https://arxiv.org/abs/1811.03604) | 2018 · arXiv preprint | Gboard 联邦学习键盘预测（RNN LM，FederatedAveraging）。端侧个性化学习的产业起点。 |
| ○ | [Applied Federated Learning: Improving Google Keyboard Query Suggestions](https://arxiv.org/abs/1812.02903) | 2018 · arXiv preprint | Applied Federated Learning：Gboard 查询建议的联邦学习落地经验。 |
| ○ | [Tracing a Loose Wordhood for Chinese Input Method Engine](https://arxiv.org/abs/1712.04158) | 2017 · arXiv preprint | 为输入法定义『松散词界』（loose wordhood）以缓解词组割裂——对应 docs/01 第四.1 节的『词组割裂』问题。 |

## B. 中文拼写纠错 / 字音字形预训练 / G2P（7）

| | 论文 | 年份 / 出处 | 与本项目的关联 |
| --- | --- | --- | --- |
| ● | [Chinese Spelling Correction: A Comprehensive Survey of Progress, Challenges, and Opportunities](https://arxiv.org/abs/2502.11508) | 2025 · arXiv preprint | CSC 综述（2025）：错误主要来源于拼音输入法同音字。理解同音消歧任务谱系的入口。 |
| ● | [g2pW: A Conditional Weighted Softmax BERT for Polyphone Disambiguation in Mandarin](https://arxiv.org/abs/2203.10430) | 2022 · Proceedings of Interspeech 2022 | Interspeech 2022：g2pW，条件加权 softmax BERT 做多音字消歧——docs/01 指定的离线注音工具，必引。 |
| ● | [ChineseBERT: Chinese Pretraining Enhanced by Glyph and Pinyin Information](https://arxiv.org/abs/2106.16038) | 2021 · 59th Annual Meeting of the ACL and the 11th International Joint Conference on… | ACL 2021：ChineseBERT，把字形与拼音嵌入融合进预训练。V2 热启动候选（若要拼音感知初始化）。 |
| ● | [Spelling Error Correction with Soft-Masked BERT](https://arxiv.org/abs/2005.07421) | 2020 · 58th Annual Meeting of the ACL | ACL 2020：Soft-Masked BERT（检测网络软掩码纠正网络）。专利 CN115437511A 用它做拼音→汉字；其『检测-纠正』双头思路可迁移到音节子集打分。 |
| ○ | [Read, Listen, and See: Leveraging Multimodal Information Helps Chinese Spell Checking](https://aclanthology.org/2021.findings-acl.64/) | 2021 · Findings of the ACL: ACL-IJCNLP 2021 | ACL Findings 2021：ReaLiSe，融合字音/字形多模态信息的 CSC。音节嵌入如何与字嵌入联合训练的参考。 |
| ○ | [PLOME: Pre-training with Misspelled Knowledge for Chinese Spelling Correction](https://aclanthology.org/2021.acl-long.233/) | 2021 · 59th Annual Meeting of the ACL and the 11th International Joint Conference on… | ACL 2021：PLOME，用拼错知识（字音/字形混淆）做预训练。同音子集监督信号的预训练化思路。 |
| ○ | [FASPell: A Fast, Adaptable, Simple, Powerful Chinese Spell Checker Based On DAE-Decoder Paradigm](https://aclanthology.org/D19-5522/) | 2019 · 5th Workshop on Noisy User-generated Text (W-NUT 2019) | W-NUT 2019：FASPell，DAE + 置信度-相似度解码器，不用混淆集。同音/形近候选过滤的经典做法。 |

## C. 非自回归生成与解码搜索（6）

| | 论文 | 年份 / 出处 | 与本项目的关联 |
| --- | --- | --- | --- |
| ● | [A Survey on Non-Autoregressive Generation for Neural Machine Translation and Beyond](https://arxiv.org/abs/2204.09269) | 2022 · arXiv preprint | NAR 生成综述：理解 V1 条件独立缺陷与迭代精化路线的框架。 |
| ● | [Mask-Predict: Parallel Decoding of Conditional Masked Language Models](https://arxiv.org/abs/1904.09324) | 2019 · 2019 EMNLP (EMNLP) | EMNLP 2019：Mask-Predict，迭代掩码-重预测的并行解码，可作为 V1 多轮精化的替代方案。 |
| ● | [Understanding Knowledge Distillation in Non-autoregressive Machine Translation](https://arxiv.org/abs/1911.02727) | 2019 · ICLR (ICLR) | ICLR 2020：解释为何 NAR 依赖蒸馏（降低数据复杂度）。V1 用 AR 教师蒸馏时的依据。 |
| ● | [Non-Autoregressive Neural Machine Translation](https://arxiv.org/abs/1711.02281) | 2017 · ICLR (ICLR) | ICLR 2018：非自回归 NMT 奠基文（知识蒸馏 + 长度预测）。V1 的理论源头。 |
| ○ | [Levenshtein Transformer](https://arxiv.org/abs/1905.11006) | 2019 · NeurIPS (NeurIPS) | NeurIPS 2019：Levenshtein Transformer，插入/删除式部分自回归精化。 |
| ○ | [Beam Search Strategies for Neural Machine Translation](https://arxiv.org/abs/1702.01806) | 2017 · First Workshop on Neural Machine Translation | Beam Search 策略实证（长度惩罚、覆盖）。CPU 侧 Beam=6~8 重排时的调参依据。 |

## D. 投机解码：通用机制（11）

| | 论文 | 年份 / 出处 | 与本项目的关联 |
| --- | --- | --- | --- |
| ★★ | [EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees](https://arxiv.org/abs/2406.16858) | 2024 · 2024 EMNLP | EMNLP 2024：EAGLE-2，上下文感知的动态草稿树——与 docs/03 的静态 Tree-Mask 多候选并行验证思路直接相关。 |
| ★★ | [SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification](https://arxiv.org/abs/2305.09781) | 2023 · 29th ACM Symposium on Operating Systems Principles (SOSP) | ASPLOS 2024：SpecInfer，小模型草稿组成 token 树、一次前向树状验证。docs/03 的 Tree-Mask 验证机制源头。 |
| ★★ | [REST: Retrieval-Based Speculative Decoding](https://arxiv.org/abs/2311.08252) | 2023 · 2024 Conference of the North American Chapter of the ACL (NAACL) | NAACL 2024：REST，用检索（近似后缀匹配）构造草稿 Trie 再验证——与『CPU n-gram/检索草稿 → NPU 验证』同构。 |
| ● | [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077) | 2024 · 41th ICML (ICML) | EAGLE：在特征层（倒数第二层）做自回归外推起草。Verify 隐状态复用的理论基础。 |
| ● | [Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads](https://arxiv.org/abs/2401.10774) | 2024 · 41th ICML (ICML) | Medusa：多解码头 + 树状注意力，无需独立草稿模型。 |
| ● | [Break the Sequential Dependency of LLM Inference Using Lookahead Decoding](https://arxiv.org/abs/2402.02057) | 2024 · 41th ICML (ICML) | ICML 2024：Lookahead Decoding，无草稿模型、无数据存储的精确并行解码。 |
| ● | [Ouroboros: Generating Longer Drafts Phrase by Phrase for Faster Speculative Decoding](https://arxiv.org/abs/2402.13720) | 2024 · 2024 EMNLP | EMNLP 2024：Ouroboros，短语级起草 + 目标模型复审短语池。词级草稿的思路来源。 |
| ○ | [EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test](https://arxiv.org/abs/2503.01840) | 2025 · arXiv preprint | EAGLE-3：放弃特征预测、直接做 token 预测 + 训练时测试扩展。 |
| ○ | [Speculative Decoding and Beyond: An In-Depth Survey of Techniques](https://arxiv.org/abs/2502.19732) | 2025 · arXiv preprint | 投机解码与生成精化框架综述（n-gram 草稿到草稿模型、单次/迭代验证）。 |
| ○ | [SpecEdge: Scalable Edge-Assisted Serving Framework for Interactive LLMs](https://arxiv.org/abs/2505.17052) | 2025 · arXiv preprint | SpecEdge：边缘起草、云端验证的解耦式投机服务框架（与本机 CPU+NPU 异构同构但跨设备）。 |
| ○ | [Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding](https://arxiv.org/abs/2309.08168) | 2023 · 62nd ACL | ACL 2024：Draft & Verify，跳层自投机解码，无需辅助模型。 |

## E. 投机解码 × NPU / 端侧异构（9）

| | 论文 | 年份 / 出处 | 与本项目的关联 |
| --- | --- | --- | --- |
| ★★ | [Tree Speculative Decoding with In-Call KV Repair on a Commercial Static-Graph NPU](https://arxiv.org/abs/2611.35587) | 2026 · arXiv preprint | 2026-11：在商用静态图 NPU 上做树状投机解码 + 调用内 KV 修复。与 docs/03『静态图 Tree-Mask 单次并行验证』直接撞题，必须正面引用。 |
| ★★ | [PlateauTree: Hardware-Tile-Aligned Draft-Tree Speculative Decoding on Ascend NPUs](https://arxiv.org/abs/2612.40521) | 2026 · arXiv preprint | 2026-12：PlateauTree，按硬件 tile 对齐的草稿树投机解码（昇腾 NPU）。草稿树形状与 NPU 计算单元对齐——与 L=128 静态布局设计同题。 |
| ★★ | [Accelerating Mobile Language Model via Speculative Decoding and NPU-Coordinated Execution](https://arxiv.org/abs/2510.15312) | 2025 · arXiv preprint | sd.npu：商用手机 NPU 上的投机解码 + 流水线 chunked prefill（面向端侧 RAG）。『把空闲 NPU 周期转化为有效 token 吞吐』与 docs/03 的功耗/利用率论证同题。 |
| ● | [Glimpse: Exploiting Draft Attention for Bandwidth-Efficient Verification in Mobile Edge Speculative Decoding](https://arxiv.org/abs/2611.39994) | 2026 · 2027 IEEE International Symposium on High-Performance Computer Architecture (… | HPCA 2027：Glimpse，复用草稿阶段注意力做带宽高效验证（移动边缘投机解码）。 |
| ○ | [LoopTransX: Lossless Acceleration of Looped Transformer Decoding on Mobile NPUs](https://arxiv.org/abs/2612.08874) | 2026 · arXiv preprint | LoopTransX：移动 NPU 上循环 Transformer 的无损加速。 |
| ○ | [LOON: Efficient Self-Speculative Decoding for Looped Language Models on Mobile NPUs](https://arxiv.org/abs/2612.05572) | 2026 · arXiv preprint | LOON：移动 NPU 上循环语言模型的自投机解码。 |
| ○ | [Pando: Noise-Coupled Parallel Draft Trees for Efficient Edge Speculative Decoding](https://arxiv.org/abs/2611.32269) | 2026 · arXiv preprint | Pando：噪声耦合并行草稿树用于边缘投机解码。 |
| ○ | [How Far Can Draft Trees Go? Establishing and Approaching the Throughput Oracle in Speculative Decoding](https://arxiv.org/abs/2612.18604) | 2026 · 41st AAAI Conference on Artificial Intelligence (AAAI) | AAAI 2027：草稿树吞吐上界（oracle）分析。评估 K 条候选并行验证收益时的理论参照。 |
| ○ | [HeadStart: Verifier-Guided Parallel Drafting for Speculative Decoding](https://arxiv.org/abs/2612.06227) | 2026 · arXiv preprint | HeadStart：验证器引导的并行起草。 |

## F. 量化 QAT / 端侧小模型 / NPU 推理系统（16）

| | 论文 | 年份 / 出处 | 与本项目的关联 |
| --- | --- | --- | --- |
| ★★ | [BIDENT: Heterogeneous Operator-level Mapping for Efficient Edge Inference](https://arxiv.org/abs/2606.05271) | 2026 · arXiv preprint | BIDENT（2026-06）：Intel Core Ultra（Lunar Lake）上 CPU/iGPU/NPU 算子级异构映射，OpenVINO + NNCF INT8。与 docs/01『CPU 算两端、NPU 算主干』在同一硬件栈上撞题，需引用并说明差异。 |
| ● | [Fast On-device LLM Inference with NPUs](https://arxiv.org/abs/2407.05858) | 2024 · arXiv preprint | mllm-NPU：首个利用端侧 NPU 卸载的 LLM 推理系统，提示/模型三级重构以适配静态图。与 docs/01 三段式切分（CPU 嵌入 + NPU 主干 + CPU 输出头）的动机一致。 |
| ● | [MiniRBT: A Two-stage Distilled Small Chinese Pre-trained Model](https://arxiv.org/abs/2304.00717) | 2023 · arXiv preprint | MiniRBT：两阶段蒸馏的小中文预训练模型——docs/01 指定的 V1/V2 热启动权重，必引。 |
| ● | [A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295) | 2021 · arXiv preprint | Qualcomm 量化白皮书：PTQ/QAT 流水线与 8-bit 实践。docs/01『BF16 + 尾段 QAT』配方的直接参考。 |
| ● | [Learned Step Size Quantization](https://arxiv.org/abs/1902.08153) | 2019 · ICLR (ICLR) | ICLR 2020：LSQ，可学习的量化步长。尾段 QAT 调参（尤其输出头）的依据。 |
| ● | [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877) | 2017 · IEEE Conference on Computer Vision and Pattern Recognition (CVPR) | CVPR 2018：整数-only 推理 + QAT 训练流程（STE 雏形）。INT8 QAT 的起点。 |
| ○ | [MobileLLM-R2: Advancing On-Device Language Models from Reasoning to Agents](https://arxiv.org/abs/2611.39870) | 2026 · arXiv preprint | MobileLLM-R2：从推理到 Agent 的端侧小模型全链路训练配方（2026-11）。 |
| ○ | [The Era of 1-bit LLMs: All Large Language Models are in 1.58 Bits](https://arxiv.org/abs/2402.17764) | 2024 · arXiv preprint | BitNet b1.58：三值权重。docs/01『为何不上 INT2』论证的对照对象。 |
| ○ | [MobileLLM: Optimizing Sub-billion Parameter Language Models for On-Device Use Cases](https://arxiv.org/abs/2402.14905) | 2024 · 41th ICML (ICML) | ICML 2024：MobileLLM，深窄架构 + 嵌入共享。端侧亚十亿模型的架构经验。 |
| ○ | [MiniCPM: Unveiling the Potential of Small Language Models with Scalable Training Strategies](https://arxiv.org/abs/2404.06395) | 2024 · arXiv preprint | MiniCPM：小模型可扩展训练策略（WSD 学习率）。V2 训练调度参考。 |
| ○ | [PowerInfer: Fast Large Language Model Serving with a Consumer-grade GPU](https://arxiv.org/abs/2312.12456) | 2023 · 29th ACM Symposium on Operating Systems Principles (SOSP) | SOSP 2024：PowerInfer，激活稀疏驱动的 CPU/GPU 协同推理。 |
| ○ | [LLM in a flash: Efficient Large Language Model Inference with Limited Memory](https://arxiv.org/abs/2312.11514) | 2023 · 62nd ACL | ACL 2024：LLM in a flash，闪存按需加载推理。 |
| ○ | [SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models](https://arxiv.org/abs/2211.10438) | 2022 · 40th ICML (ICML) | ICML 2023：SmoothQuant，激活离群值迁移到权重以做 W8A8。规避 NPU INT8 掉点的对照方法。 |
| ○ | [A Survey of Quantization Methods for Efficient Neural Network Inference](https://arxiv.org/abs/2103.13630) | 2021 · Low-Power Computer Vision: Improving the Efficiency of Artificial Intelligenc… | 量化方法综述（书章）。 |
| ○ | [MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers](https://arxiv.org/abs/2002.10957) | 2020 · arXiv preprint | MiniLM：深层自注意力蒸馏。 |
| ○ | [TinyBERT: Distilling BERT for Natural Language Understanding](https://arxiv.org/abs/1909.10351) | 2019 · Findings of the ACL: EMNLP 2020 | Findings EMNLP 2020：TinyBERT，两阶段 Transformer 蒸馏。 |

## G. Logit 空间个性化 / 记忆表 / 平滑（6）

| | 论文 | 年份 / 出处 | 与本项目的关联 |
| --- | --- | --- | --- |
| ★★ | [Rethinking Personalized Generation: Test-Time Alignment via Factorized Ranking Models](https://arxiv.org/abs/2609.35695) | 2026 · NeurIPS (NeurIPS) | NeurIPS 2026：用分解排序模型做测试时对齐，把隐藏空间方向投影到词表做 steering——与 docs/04 的『优势偏置投影到音节子集』同属 logit 空间测试时适配，需对比。 |
| ★★ | [Cautious Context Steering for Language Model Personalization](https://arxiv.org/abs/2608.05813) | 2026 · arXiv preprint | Cautious Context Steering（2026-08）：按历史条件 LM 相对基线的优势 A_t 决定在哪些位置、以多强 steering——与 docs/04 的『仅在正负候选分歧的首个字位写入』+ 硬截断信任域高度同构。 |
| ● | [Low-Bit N-Gram Embeddings for Language Models](https://arxiv.org/abs/2610.31646) | 2026 · arXiv preprint | 低比特 n-gram 嵌入表（2026-10）：哈希 n-gram 表压缩到 1–2 bit 仍保留大部分收益。若引入哈希记忆表时的压缩参考。 |
| ● | [Stay on topic with Classifier-Free Guidance](https://arxiv.org/abs/2306.17806) | 2023 · arXiv preprint | Classifier-Free Guidance 用于纯语言建模的推理时技术。logit 空间加性调制的最简形式之一。 |
| ● | [An Empirical Study of Smoothing Techniques for Language Modeling](https://aclanthology.org/P96-1041/) | 1996 · 34th Annual Meeting of the ACL | ACL 1996：平滑技术实证研究（含 Kneser-Ney）。CPU 侧三元 Draft 的平滑与回退设计依据。 |
| ○ | [Personalization of Large Language Models: A Survey](https://arxiv.org/abs/2411.00027) | 2024 · Transactions on Machine Learning Research (TMLR) | 个性化 LLM 综述（TMLR）：术语与分类，写相关工作时的框架。 |
