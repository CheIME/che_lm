"""Build a Zotero-importable reading list for che_lm from verified metadata.

Usage : python scripts/make_zotero_import.py [papers/zotero_import_<DATE>.meta.json]
Inputs : arXiv API dump (title / authors / date / DOI / comment per id), saved next to
         the outputs so the list can be regenerated offline.
Outputs: papers/zotero_import_<DATE>.{ris,bib,md}

Metadata discipline (same as paper/references.bib):
- arXiv entries: title / authors / date come from the arXiv API; venue is set only
  when the arXiv comment / DOI / journal_ref states it.
- ACL Anthology entries: title / authors / pages / DOI come from the official .bib.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

DATE = "2026-12-30"
OUT_DIR = Path(__file__).resolve().parents[1] / "papers"
OUT_DIR.mkdir(exist_ok=True)
META = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DIR / f"zotero_import_{DATE}.meta.json"

meta = json.loads(META.read_text(encoding="utf-8"))

ACL_PUB = "Association for Computational Linguistics"

# priority: 2 = direct collision with our claimed contributions
#           1 = core reading for this project
#           0 = extended / background
THEMES = {
    "A": "拼音输入法 / 端侧 IME",
    "B": "中文拼写纠错 / 字音字形预训练 / G2P",
    "C": "非自回归生成与解码搜索",
    "D": "投机解码：通用机制",
    "E": "投机解码 × NPU / 端侧异构",
    "F": "量化 QAT / 端侧小模型 / NPU 推理系统",
    "G": "Logit 空间个性化 / 记忆表 / 平滑",
}

# Second, cross-cutting axis: which part of che_lm a paper transfers INTO.
# A paper may land in several components; this is the view an engineering
# project consumes, as opposed to the source-discipline view above.
COMPONENTS = {
    "nar": "V1 非自回归模型 / 音节约束输出头",
    "draft": "CPU Draft：词库 / 三元 LM / 切分",
    "verify": "NPU Verify：投机解码 / 树验证 / 因果打分",
    "deploy": "部署：INT8 QAT / OpenVINO 静态图 / CPU–NPU 切分",
    "personal": "个性化：kNN-LM / 对比记忆 / logit 调制",
    "system": "输入法系统工程：TSF/IPC/异步交互/产品纠错",
    "eval": "数据与评测：基准 / 输入噪声 / 注音 / 打字日志",
    "model": "小模型与蒸馏：架构 / 预训练 / 热启动",
}
COMPONENT_MAP = {
    # A
    "2612.23074": ["verify", "deploy"], "2604.14159": ["personal", "system"],
    "2608.25343": ["system", "draft"], "sun-etal-2024-exploring": ["nar", "eval"],
    "2410.15575": ["draft", "system"], "2203.00249": ["verify"], "2311.01166": ["personal", "system"],
    "1712.04158": ["draft"], "1805.00741": ["draft", "eval"], "2302.07324": ["eval"],
    "1811.03604": ["personal"], "1812.02903": ["personal"], "attninput-openreview": ["verify", "model"],
    # B
    "2502.11508": ["nar"], "2005.07421": ["nar"], "hong-etal-2019-faspell": ["nar", "draft"],
    "xu-etal-2021-read": ["nar"], "liu-etal-2021-plome": ["nar"], "2106.16038": ["model"],
    "2203.10430": ["eval"],
    # C
    "2204.09269": ["nar"], "1711.02281": ["nar"], "1904.09324": ["nar"], "1905.11006": ["nar"],
    "1911.02727": ["nar"], "1702.01806": ["verify", "draft"],
    # D
    "2401.15077": ["verify"], "2406.16858": ["verify"], "2503.01840": ["verify"], "2401.10774": ["verify"],
    "2305.09781": ["verify"], "2309.08168": ["verify"], "2402.02057": ["verify"],
    "2311.08252": ["verify", "draft"], "2402.13720": ["verify", "draft"], "2502.19732": ["verify"],
    "2505.17052": ["verify", "system"],
    # E
    "2510.15312": ["deploy", "system"], "2611.35587": ["verify", "deploy"], "2612.40521": ["verify", "deploy"],
    "2611.39994": ["verify"], "2612.08874": ["deploy"], "2612.05572": ["deploy", "verify"],
    "2611.32269": ["verify"], "2612.18604": ["verify"], "2612.06227": ["verify", "draft"],
    # F
    "1712.05877": ["deploy"], "1902.08153": ["deploy"], "2106.08295": ["deploy"], "2103.13630": ["deploy"],
    "2211.10438": ["deploy"], "2402.17764": ["deploy"], "2402.14905": ["model"], "2611.39870": ["model"],
    "2404.06395": ["model"], "2407.05858": ["deploy"], "2312.12456": ["deploy"], "2312.11514": ["deploy"],
    "2606.05271": ["deploy"], "1909.10351": ["model"], "2002.10957": ["model"], "2304.00717": ["model"],
    # G
    "2306.17806": ["personal"], "2411.00027": ["personal"], "2609.35695": ["personal"],
    "2608.05813": ["personal"], "2610.31646": ["personal", "draft"], "chen-goodman-1996-empirical": ["draft"],
}

E: list[dict] = []


def ax(aid: str, theme: str, prio: int, note: str, *, venue: str | None = None,
       doi: str | None = None, pages: str | None = None, kind: str | None = None,
       publisher: str = "") -> None:
    m = meta[aid]
    typ = kind or ("CONF" if venue else "UNPD")
    E.append(dict(
        key=aid, type=typ, theme=theme, prio=prio, note=note,
        title=m["title"], authors=m["authors"], year=int(m["published"][:4]),
        date=m["published"], venue=venue or "arXiv preprint", arxiv=aid,
        doi=doi or m["doi"], pages=pages, url=f"https://arxiv.org/abs/{aid}",
        category=m["category"], publisher=publisher,
    ))


def manual(key: str, typ: str, theme: str, prio: int, note: str, *, title: str,
           authors: list[str], year: int, venue: str, doi: str = "", pages: str = "",
           url: str = "", arxiv: str = "", date: str = "", publisher: str = ACL_PUB) -> None:
    E.append(dict(key=key, type=typ, theme=theme, prio=prio, note=note, title=title,
                  authors=authors, year=year, date=date or str(year), venue=venue,
                  arxiv=arxiv, doi=doi, pages=pages, url=url, category="", publisher=publisher))


ACL62L = "Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)"
ACL59L = ("Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics "
          "and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers)")
EMNLP2024 = "Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing"

# --- A. 拼音输入法 / 端侧 IME -------------------------------------------------
ax("2612.23074", "A", 2,
   "直接撞题：候选池 + 因果字级 LM 重排，INT8 mmap，每字一次量化行点积替代全词表 softmax，0.14ms/键。"
   "与 docs/01 的 CPU 切片打分、docs/03 的 Verify 路线 A 几乎同题（差异：ARM NEON、无 NPU）。")
ax("2604.14159", "A", 2,
   "端侧 LLM 驱动的个人化输入法 HUOZIIME：后训练注入个性化数据 + 本地向量记忆库（Retrieval@4）。"
   "与 docs/04 的个人记忆库、docs/01 的动态学习目标重叠，需正面对比。")
ax("2608.25343", "A", 2,
   "EMNLP 2026 Industry：生产环境输入法查询纠错（GUIDE），音形共享 ID 的生成式无监督方案，含在线 A/B。"
   "输入法产品侧纠错的最新产业基线。",
   venue=EMNLP2024.replace("2024", "2026") + ": Industry Track")
manual("sun-etal-2024-exploring", "CONF", "A", 1,
       "ACL 2024 短文：条件变分机制 CV-IME，≤32MB / ≤30ms 的端侧 PinyinIME 约束，PD 基准（全拼/简拼，9 键/26 键）。"
       "与 V1 的 NAR 候选生成 + 低资源约束直接可比。",
       title="Exploring Conditional Variational Mechanism to {P}inyin Input Method for "
             "Addressing One-to-Many Mappings in Low-Resource Scenarios",
       authors=["Sun, Bin", "Li, Jianfeng", "Zhou, Hao", "Meng, Fandong", "Li, Kan", "Zhou, Jie"],
       year=2024, venue=ACL62L.replace("(Volume 1: Long Papers)", "(Volume 2: Short Papers)"),
       doi="10.18653/v1/2024.acl-short.56", pages="616--629",
       url="https://aclanthology.org/2024.acl-short.56/")
ax("2410.15575", "A", 1,
   "EMNLP 2024 Industry：Gboard 解码器把 NN-LM 输出在运行时转成 FST 搜索空间（Neural Search Space）。"
   "产业界的『神经 LM + lattice 搜索』范式，对应 docs/01 的 N-gram Beam Search 重排设计。",
   venue=EMNLP2024 + ": Industry Track", doi="10.18653/v1/2024.emnlp-industry.93",
   pages="1245--1254", publisher=ACL_PUB)
ax("2203.00249", "A", 1,
   "ACL 2022：把中文 GPT 改造为拼音输入法（PinyinGPT），系统研究冻结/微调、拼接入方式的精度-延迟权衡。"
   "自回归 Verify LM（docs/03 路线 A）最直接的中文先例。",
   venue="Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
   publisher=ACL_PUB)
ax("2311.01166", "A", 1,
   "『Generative Input』范式：不假设拼音正确、利用用户反馈做个性化。与 docs/04 的反馈驱动个性化目标一致。")
ax("1712.04158", "A", 0,
   "为输入法定义『松散词界』（loose wordhood）以缓解词组割裂——对应 docs/01 第四.1 节的『词组割裂』问题。")
ax("1805.00741", "A", 0,
   "KNPTC：知识 + NMT 的中文拼音打字纠错，含模糊音/切分噪声建模，可参考其噪声注入策略。")
ax("2302.07324", "A", 0,
   "ACL 2023：READIN，带真实输入噪声（拼音/语音/OCR）的中文多任务基准，可用于鲁棒性评测。",
   venue="Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)",
   publisher=ACL_PUB)
ax("1811.03604", "A", 0,
   "Gboard 联邦学习键盘预测（RNN LM，FederatedAveraging）。端侧个性化学习的产业起点。")
ax("1812.02903", "A", 0,
   "Applied Federated Learning：Gboard 查询建议的联邦学习落地经验。")
manual("attninput-openreview", "UNPD", "A", 1,
       "OpenReview 预印本（Q3ypqU89Js）：AttnInput，用参数高效侧网络把拼音特征接入 LM 推理做上下文感知拼音输入，"
       "含约束训练/推理保证音节对齐。与 docs/03 路线 B / 侧网络思路相关。作者与发表状态未核实。",
       title="AttnInput: Advancing Context-Aware Pinyin Input with Efficient Language Model Integration",
       authors=[], year=2026, venue="OpenReview submission (venue unverified)",
       url="https://openreview.net/pdf?id=Q3ypqU89Js", publisher="OpenReview")

# --- B. 中文拼写纠错 / 字音字形预训练 / G2P ----------------------------------
ax("2502.11508", "B", 1,
   "CSC 综述（2025）：错误主要来源于拼音输入法同音字。理解同音消歧任务谱系的入口。")
ax("2005.07421", "B", 1,
   "ACL 2020：Soft-Masked BERT（检测网络软掩码纠正网络）。专利 CN115437511A 用它做拼音→汉字；"
   "其『检测-纠正』双头思路可迁移到音节子集打分。",
   venue="Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics",
   publisher=ACL_PUB)
manual("hong-etal-2019-faspell", "CONF", "B", 0,
       "W-NUT 2019：FASPell，DAE + 置信度-相似度解码器，不用混淆集。同音/形近候选过滤的经典做法。",
       title="{FASP}ell: A Fast, Adaptable, Simple, Powerful {C}hinese Spell Checker Based On {DAE}-Decoder Paradigm",
       authors=["Hong, Yuzhong", "Yu, Xianguo", "He, Neng", "Liu, Nan", "Liu, Junhui"],
       year=2019, venue="Proceedings of the 5th Workshop on Noisy User-generated Text (W-NUT 2019)",
       doi="10.18653/v1/D19-5522", pages="160--169", url="https://aclanthology.org/D19-5522/")
manual("xu-etal-2021-read", "CONF", "B", 0,
       "ACL Findings 2021：ReaLiSe，融合字音/字形多模态信息的 CSC。音节嵌入如何与字嵌入联合训练的参考。",
       title="Read, Listen, and See: Leveraging Multimodal Information Helps {C}hinese Spell Checking",
       authors=["Xu, Heng-Da", "Li, Zhongli", "Zhou, Qingyu", "Li, Chao", "Wang, Zizhen", "Cao, Yunbo",
                "Huang, Heyan", "Mao, Xian-Ling"],
       year=2021, venue="Findings of the Association for Computational Linguistics: ACL-IJCNLP 2021",
       doi="10.18653/v1/2021.findings-acl.64", pages="716--728",
       url="https://aclanthology.org/2021.findings-acl.64/", arxiv="2105.12306")
manual("liu-etal-2021-plome", "CONF", "B", 0,
       "ACL 2021：PLOME，用拼错知识（字音/字形混淆）做预训练。同音子集监督信号的预训练化思路。",
       title="{PLOME}: Pre-training with Misspelled Knowledge for {C}hinese Spelling Correction",
       authors=["Liu, Shulin", "Yang, Tao", "Yue, Tianchi", "Zhang, Feng", "Wang, Di"],
       year=2021, venue=ACL59L, doi="10.18653/v1/2021.acl-long.233", pages="2991--3000",
       url="https://aclanthology.org/2021.acl-long.233/")
ax("2106.16038", "B", 1,
   "ACL 2021：ChineseBERT，把字形与拼音嵌入融合进预训练。V2 热启动候选（若要拼音感知初始化）。",
   venue=ACL59L, publisher=ACL_PUB)
ax("2203.10430", "B", 1,
   "Interspeech 2022：g2pW，条件加权 softmax BERT 做多音字消歧——docs/01 指定的离线注音工具，必引。",
   venue="Proceedings of Interspeech 2022", publisher="ISCA")

# --- C. 非自回归生成与解码搜索 ---------------------------------------------
ax("2204.09269", "C", 1, "NAR 生成综述：理解 V1 条件独立缺陷与迭代精化路线的框架。")
ax("1711.02281", "C", 1, "ICLR 2018：非自回归 NMT 奠基文（知识蒸馏 + 长度预测）。V1 的理论源头。",
   venue="International Conference on Learning Representations (ICLR)")
ax("1904.09324", "C", 1, "EMNLP 2019：Mask-Predict，迭代掩码-重预测的并行解码，可作为 V1 多轮精化的替代方案。",
   venue="Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing (EMNLP)",
   publisher=ACL_PUB)
ax("1905.11006", "C", 0, "NeurIPS 2019：Levenshtein Transformer，插入/删除式部分自回归精化。",
   venue="Advances in Neural Information Processing Systems 32 (NeurIPS)")
ax("1911.02727", "C", 1, "ICLR 2020：解释为何 NAR 依赖蒸馏（降低数据复杂度）。V1 用 AR 教师蒸馏时的依据。",
   venue="International Conference on Learning Representations (ICLR)")
ax("1702.01806", "C", 0,
   "Beam Search 策略实证（长度惩罚、覆盖）。CPU 侧 Beam=6~8 重排时的调参依据。",
   venue="Proceedings of the First Workshop on Neural Machine Translation", doi="10.18653/v1/W17-3207",
   publisher=ACL_PUB)

# --- D. 投机解码：通用机制 ---------------------------------------------------
ICML = "Proceedings of the {}th International Conference on Machine Learning (ICML)"
ax("2401.15077", "D", 1, "EAGLE：在特征层（倒数第二层）做自回归外推起草。Verify 隐状态复用的理论基础。",
   venue=ICML.format(41))
ax("2406.16858", "D", 2,
   "EMNLP 2024：EAGLE-2，上下文感知的动态草稿树——与 docs/03 的静态 Tree-Mask 多候选并行验证思路直接相关。",
   venue=EMNLP2024, doi="10.18653/v1/2024.emnlp-main.422", publisher=ACL_PUB)
ax("2503.01840", "D", 0, "EAGLE-3：放弃特征预测、直接做 token 预测 + 训练时测试扩展。")
ax("2401.10774", "D", 1, "Medusa：多解码头 + 树状注意力，无需独立草稿模型。", venue=ICML.format(41))
ax("2305.09781", "D", 2,
   "ASPLOS 2024：SpecInfer，小模型草稿组成 token 树、一次前向树状验证。docs/03 的 Tree-Mask 验证机制源头。",
   venue="Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP)",
   doi="10.1145/3620666.3651335")
ax("2309.08168", "D", 0, "ACL 2024：Draft & Verify，跳层自投机解码，无需辅助模型。",
   venue=ACL62L, doi="10.18653/v1/2024.acl-long.607", publisher=ACL_PUB)
ax("2402.02057", "D", 1, "ICML 2024：Lookahead Decoding，无草稿模型、无数据存储的精确并行解码。", venue=ICML.format(41))
ax("2311.08252", "D", 2,
   "NAACL 2024：REST，用检索（近似后缀匹配）构造草稿 Trie 再验证——与『CPU n-gram/检索草稿 → NPU 验证』同构。",
   venue="Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics (NAACL)",
   publisher=ACL_PUB)
ax("2402.13720", "D", 1, "EMNLP 2024：Ouroboros，短语级起草 + 目标模型复审短语池。词级草稿的思路来源。",
   venue=EMNLP2024, publisher=ACL_PUB)
ax("2502.19732", "D", 0, "投机解码与生成精化框架综述（n-gram 草稿到草稿模型、单次/迭代验证）。")
ax("2505.17052", "D", 0, "SpecEdge：边缘起草、云端验证的解耦式投机服务框架（与本机 CPU+NPU 异构同构但跨设备）。")

# --- E. 投机解码 × NPU / 端侧异构 ------------------------------------------
ax("2510.15312", "E", 2,
   "sd.npu：商用手机 NPU 上的投机解码 + 流水线 chunked prefill（面向端侧 RAG）。"
   "『把空闲 NPU 周期转化为有效 token 吞吐』与 docs/03 的功耗/利用率论证同题。")
ax("2611.35587", "E", 2,
   "2026-11：在商用静态图 NPU 上做树状投机解码 + 调用内 KV 修复。与 docs/03『静态图 Tree-Mask 单次并行验证』直接撞题，必须正面引用。")
ax("2612.40521", "E", 2,
   "2026-12：PlateauTree，按硬件 tile 对齐的草稿树投机解码（昇腾 NPU）。草稿树形状与 NPU 计算单元对齐——与 L=128 静态布局设计同题。")
ax("2611.39994", "E", 1, "HPCA 2027：Glimpse，复用草稿阶段注意力做带宽高效验证（移动边缘投机解码）。",
   venue="2027 IEEE International Symposium on High-Performance Computer Architecture (HPCA)", publisher="IEEE")
ax("2612.08874", "E", 0, "LoopTransX：移动 NPU 上循环 Transformer 的无损加速。")
ax("2612.05572", "E", 0, "LOON：移动 NPU 上循环语言模型的自投机解码。")
ax("2611.32269", "E", 0, "Pando：噪声耦合并行草稿树用于边缘投机解码。")
ax("2612.18604", "E", 0, "AAAI 2027：草稿树吞吐上界（oracle）分析。评估 K 条候选并行验证收益时的理论参照。",
   venue="Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI)", publisher="AAAI Press")
ax("2612.06227", "E", 0, "HeadStart：验证器引导的并行起草。")

# --- F. 量化 QAT / 端侧小模型 / NPU 推理系统 --------------------------------
ax("1712.05877", "F", 1, "CVPR 2018：整数-only 推理 + QAT 训练流程（STE 雏形）。INT8 QAT 的起点。",
   venue="Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)",
   doi="10.1109/CVPR.2018.00286", publisher="IEEE")
ax("1902.08153", "F", 1, "ICLR 2020：LSQ，可学习的量化步长。尾段 QAT 调参（尤其输出头）的依据。",
   venue="International Conference on Learning Representations (ICLR)")
ax("2106.08295", "F", 1, "Qualcomm 量化白皮书：PTQ/QAT 流水线与 8-bit 实践。docs/01『BF16 + 尾段 QAT』配方的直接参考。")
ax("2103.13630", "F", 0, "量化方法综述（书章）。", kind="CHAP",
   venue="Low-Power Computer Vision: Improving the Efficiency of Artificial Intelligence (book chapter)")
ax("2211.10438", "F", 0, "ICML 2023：SmoothQuant，激活离群值迁移到权重以做 W8A8。规避 NPU INT8 掉点的对照方法。",
   venue=ICML.format(40))
ax("2402.17764", "F", 0, "BitNet b1.58：三值权重。docs/01『为何不上 INT2』论证的对照对象。")
ax("2402.14905", "F", 0, "ICML 2024：MobileLLM，深窄架构 + 嵌入共享。端侧亚十亿模型的架构经验。", venue=ICML.format(41))
ax("2611.39870", "F", 0, "MobileLLM-R2：从推理到 Agent 的端侧小模型全链路训练配方（2026-11）。")
ax("2404.06395", "F", 0, "MiniCPM：小模型可扩展训练策略（WSD 学习率）。V2 训练调度参考。")
ax("2407.05858", "F", 1,
   "mllm-NPU：首个利用端侧 NPU 卸载的 LLM 推理系统，提示/模型三级重构以适配静态图。"
   "与 docs/01 三段式切分（CPU 嵌入 + NPU 主干 + CPU 输出头）的动机一致。")
ax("2312.12456", "F", 0, "SOSP 2024：PowerInfer，激活稀疏驱动的 CPU/GPU 协同推理。",
   venue="Proceedings of the 29th ACM Symposium on Operating Systems Principles (SOSP)")
ax("2312.11514", "F", 0, "ACL 2024：LLM in a flash，闪存按需加载推理。", venue=ACL62L, publisher=ACL_PUB)
ax("2606.05271", "F", 2,
   "BIDENT（2026-06）：Intel Core Ultra（Lunar Lake）上 CPU/iGPU/NPU 算子级异构映射，OpenVINO + NNCF INT8。"
   "与 docs/01『CPU 算两端、NPU 算主干』在同一硬件栈上撞题，需引用并说明差异。")
ax("1909.10351", "F", 0, "Findings EMNLP 2020：TinyBERT，两阶段 Transformer 蒸馏。",
   venue="Findings of the Association for Computational Linguistics: EMNLP 2020", publisher=ACL_PUB)
ax("2002.10957", "F", 0, "MiniLM：深层自注意力蒸馏。")
ax("2304.00717", "F", 1, "MiniRBT：两阶段蒸馏的小中文预训练模型——docs/01 指定的 V1/V2 热启动权重，必引。")

# --- G. Logit 空间个性化 / 记忆表 / 平滑 -------------------------------------
ax("2306.17806", "G", 1, "Classifier-Free Guidance 用于纯语言建模的推理时技术。logit 空间加性调制的最简形式之一。")
ax("2411.00027", "G", 0, "个性化 LLM 综述（TMLR）：术语与分类，写相关工作时的框架。", kind="JOUR",
   venue="Transactions on Machine Learning Research (TMLR)")
ax("2609.35695", "G", 2,
   "NeurIPS 2026：用分解排序模型做测试时对齐，把隐藏空间方向投影到词表做 steering——"
   "与 docs/04 的『优势偏置投影到音节子集』同属 logit 空间测试时适配，需对比。",
   venue="Advances in Neural Information Processing Systems 39 (NeurIPS)")
ax("2608.05813", "G", 2,
   "Cautious Context Steering（2026-08）：按历史条件 LM 相对基线的优势 A_t 决定在哪些位置、以多强 steering——"
   "与 docs/04 的『仅在正负候选分歧的首个字位写入』+ 硬截断信任域高度同构。")
ax("2610.31646", "G", 1,
   "低比特 n-gram 嵌入表（2026-10）：哈希 n-gram 表压缩到 1–2 bit 仍保留大部分收益。若引入哈希记忆表时的压缩参考。")
manual("chen-goodman-1996-empirical", "CONF", "G", 1,
       "ACL 1996：平滑技术实证研究（含 Kneser-Ney）。CPU 侧三元 Draft 的平滑与回退设计依据。",
       title="An Empirical Study of Smoothing Techniques for Language Modeling",
       authors=["Chen, Stanley F.", "Goodman, Joshua"], year=1996,
       venue="34th Annual Meeting of the Association for Computational Linguistics",
       doi="10.3115/981863.981904", pages="310--318", url="https://aclanthology.org/P96-1041/")


# ---------------------------------------------------------------------------
# Renderers
# ---------------------------------------------------------------------------
def bib_key(e: dict) -> str:
    if not (e["key"][0].isdigit() and "." in e["key"]) and e["key"] != "attninput-openreview":
        return e["key"]
    names = [a for a in e["authors"] if a.strip()]
    last = re.sub(r"[^A-Za-z]", "", (names[0].split(",")[0] if names else "anon").split()[-1]).lower() or "anon"
    words = [w for w in (re.sub(r"[^A-Za-z0-9]", "", tok).lower() for tok in e["title"].split()) if w]
    stop = {"a", "an", "the", "on", "for", "of", "and", "with", "to", "in", "via", "fast", "simple", "towards"}
    word = next((w for w in words if w not in stop and len(w) > 2), words[0] if words else "paper")
    return f"{last}{e['year']}{word}"


def bib_authors(authors: list[str]) -> str:
    out = []
    for a in authors:
        if not a.strip():
            continue
        if "," in a:
            last, first = [x.strip() for x in a.split(",", 1)]
            out.append(f"{first} {last}".strip())
        else:
            out.append(a.strip())
    return " and ".join(out) or "{{Anonymous}}"


def ris_authors(authors: list[str]) -> list[str]:
    out = []
    for a in authors:
        if not a.strip():
            continue
        if "," in a:
            out.append(a.strip())
            continue
        parts = a.split()
        out.append(f"{parts[-1]}, {' '.join(parts[:-1])}" if len(parts) > 1 else parts[0])
    return out


PRIO_MARK = {2: "★★", 1: "●", 0: "○"}


def write_ris(path: Path) -> None:
    lines = []
    for e in E:
        title = e["title"].replace("{", "").replace("}", "")
        lines += [f"TY  - {e['type']}", f"TI  - {title}"]
        lines += [f"AU  - {a}" for a in ris_authors(e["authors"])]
        lines += [f"PY  - {e['year']}"]
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", e["date"]):
            y, m, d = e["date"].split("-")
            lines += [f"DA  - {y}/{m}/{d}/"]
        if e["type"] in ("CONF", "JOUR", "CHAP"):
            lines += [f"T2  - {e['venue']}"]
        if e["publisher"]:
            lines += [f"PB  - {e['publisher']}"]
        elif e["type"] == "UNPD":
            lines += ["PB  - arXiv"]
        if e["pages"]:
            sp, ep = e["pages"].split("--")
            lines += [f"SP  - {sp}", f"EP  - {ep}"]
        if e["arxiv"]:
            lines += ["DB  - arXiv", f"AN  - arXiv:{e['arxiv']}"]
        if e["doi"]:
            lines += [f"DO  - {e['doi']}"]
        elif e["arxiv"]:
            lines += [f"DO  - 10.48550/arXiv.{e['arxiv']}"]
        lines += [f"UR  - {e['url']}"]
        lines += ["KW  - che_lm", f"KW  - theme:{e['theme']}", f"KW  - priority:{e['prio']}"]
        lines += [f"KW  - component:{c}" for c in COMPONENT_MAP[e["key"]]]
        lines += [f"N1  - [{PRIO_MARK[e['prio']]} {THEMES[e['theme']]}] {e['note']}"]
        lines += ["ER  - ", ""]
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def write_bib(path: Path) -> None:
    entries = []
    for e in E:
        typ = {"CONF": "inproceedings", "JOUR": "article", "UNPD": "misc", "CHAP": "incollection"}[e["type"]]
        f = [f"@{typ}{{{e['bibkey']},",
             f"  title     = {{{e['title']}}},",
             f"  author    = {{{bib_authors(e['authors'])}}},",
             f"  year      = {{{e['year']}}},"]
        if e["type"] in ("CONF", "CHAP"):
            f += [f"  booktitle = {{{e['venue']}}},"]
        elif e["type"] == "JOUR":
            f += [f"  journal   = {{{e['venue']}}},"]
        else:
            f += [f"  howpublished = {{{e['venue']}}},"]
        if e["pages"]:
            f += [f"  pages     = {{{e['pages']}}},"]
        if e["arxiv"]:
            f += [f"  eprint    = {{{e['arxiv']}}},", "  archivePrefix = {arXiv},"]
            if e["category"]:
                f += [f"  primaryClass  = {{{e['category']}}},"]
        if e["doi"]:
            f += [f"  doi       = {{{e['doi']}}},"]
        elif e["arxiv"]:
            f += [f"  doi       = {{10.48550/arXiv.{e['arxiv']}}},"]
        f += [f"  url       = {{{e['url']}}}", "}"]
        entries.append("\n".join(f))
    header = ("% ============================================================\n"
              f"% che_lm related-work reading list, generated {DATE}\n"
              "% Metadata verified against arXiv API / ACL Anthology / CVF / PMLR.\n"
              f"% {len(E)} entries; deduplicated against paper/references.bib.\n"
              "% ============================================================\n\n")
    path.write_text(header + "\n\n".join(entries) + "\n", encoding="utf-8")


def short_venue(v: str) -> str:
    v = re.sub(r"Proceedings of the ", "", v)
    v = re.sub(r"Association for Computational Linguistics", "ACL", v)
    v = re.sub(r"International Conference on Machine Learning", "ICML", v)
    v = re.sub(r"International Conference on Learning Representations", "ICLR", v)
    v = re.sub(r"Annual Meeting of the ACL \(Volume 1: Long Papers\)", "ACL", v)
    v = re.sub(r"Annual Meeting of the ACL \(Volume 2: Short Papers\)", "ACL (short)", v)
    v = re.sub(r"Conference on Empirical Methods in Natural Language Processing", "EMNLP", v)
    v = re.sub(r"Advances in Neural Information Processing Systems \d+", "NeurIPS", v)
    return v if len(v) <= 80 else v[:77] + "…"


def write_md(path: Path) -> None:
    out = [f"# che_lm 相关工作阅读清单（{DATE}）", "",
           f"共 **{len(E)}** 篇，已与 [paper/references.bib](../paper/references.bib)（23 条）去重。",
           "元数据来源：arXiv API、ACL Anthology 官方 .bib、CVF / PMLR / ACM 官方页。会议信息仅在上述来源明确给出时填写；"
           "arXiv 预印本按 `arXiv preprint` 记录。",
           "",
           "两个组织轴：**第一部分按来源学科**（7 个主题，每篇一个），**第二部分按迁移去向**（8 个工程组件，每篇可落多个）。"
           "工程项目按第二部分消费文献；第一部分用于写相关工作。",
           "",
           f"导入 Zotero：`文件 → 导入` 选择同目录下的 `zotero_import_{DATE}.ris`（或 `.bib`）。"
           "预印本以 **Manuscript** 类型导入（Zotero 可批量改为 Preprint）。每条都带标签 `che_lm`、`theme:*`、`component:*`、`priority:*`。",
           "",
           "优先级：★★ 直接撞题，必须正面引用并对比；● 核心阅读；○ 扩展阅读。", ""]
    # --- Part 2 first: the engineering view ---------------------------------
    out += ["## 按迁移去向（工程组件）", "", "| 组件 | 篇数 | 其中 ★★ |", "| --- | --- | --- |"]
    for code, label in COMPONENTS.items():
        items = [e for e in E if code in COMPONENT_MAP[e["key"]]]
        out.append(f"| {label} | {len(items)} | {sum(e['prio'] == 2 for e in items)} |")
    out.append("")
    for code, label in COMPONENTS.items():
        items = sorted((e for e in E if code in COMPONENT_MAP[e["key"]]), key=lambda e: (-e["prio"], -e["year"]))
        out += [f"### {label}", "", "| | 论文 | 来源主题 | 年份 | 要迁移的点 |", "| --- | --- | --- | --- | --- |"]
        for e in items:
            out.append(f"| {PRIO_MARK[e['prio']]} | [{e['title'].replace('{', '').replace('}', '')}]({e['url']}) "
                       f"| {e['theme']} | {e['year']} | {e['note']} |")
        out.append("")
    out += ["## 按来源学科（主题）", ""]
    for th, name in THEMES.items():
        items = sorted((e for e in E if e["theme"] == th), key=lambda e: (-e["prio"], -e["year"]))
        out += [f"## {th}. {name}（{len(items)}）", "",
                "| | 论文 | 年份 / 出处 | 与本项目的关联 |", "| --- | --- | --- | --- |"]
        for e in items:
            out.append(f"| {PRIO_MARK[e['prio']]} | [{e['title'].replace('{', '').replace('}', '')}]({e['url']}) "
                       f"| {e['year']} · {short_venue(e['venue'])} | {e['note']} |")
        out.append("")
    path.write_text("\n".join(out), encoding="utf-8")


if __name__ == "__main__":
    used: set[str] = set()
    for e in E:
        base = bib_key(e)
        k, i = base, 0
        while k in used:
            i += 1
            k = f"{base}{'abcdefghijklmnopqrstuvwxyz'[i - 1]}"
        used.add(k)
        e["bibkey"] = k
    assert len(used) == len(E), "bib keys are not unique"
    missing = [e["key"] for e in E if e["key"] not in COMPONENT_MAP]
    assert not missing, f"entries without component mapping: {missing}"
    write_ris(OUT_DIR / f"zotero_import_{DATE}.ris")
    write_bib(OUT_DIR / f"zotero_import_{DATE}.bib")
    write_md(OUT_DIR / f"zotero_import_{DATE}.md")
    print(f"wrote {len(E)} entries to {OUT_DIR}")
    print("priority:", dict(Counter(e["prio"] for e in E)))
    print("themes:", dict(sorted(Counter(e["theme"] for e in E).items())))
