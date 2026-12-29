# Rime 整句输入评测（字错率 / 句错率）

在仓库内用**隔离的** librime 运行时测 Rime 方案的整句首选准确率，不碰系统正在用的小狼毫，
不读 `%APPDATA%\Rime`，不启动 `WeaselServer`。

## 测什么

| 指标 | 定义 | 说明 |
|---|---|---|
| **SER** 句错率 | 首选 ≠ 金句的句数 / 总句数 | top-1 口径；给 Wilson 95% CI |
| **CER** 字错率 | Σ Levenshtein(首选, 金句) / Σ 金句字数 | 汇总口径，可 > 1；另报逐句平均 |
| 归一化 | 她/它→他、的/地/得→的、其它→其他 | 与社区 rime-schema-compare 一致；**严格模式同时报** |

口径细节（与 Nova-eval README 对齐的部分保持一致，便于横向理解）：

- 每句**新建** librime 会话：无上文、无用户词库（`translator/enable_user_dict: false`）、逐句确定性。
- 取**候选菜单首项**（`--final menu`）；`--final commit` 走 `commit_composition` 取上屏文本，两者在 smoke 集上结果一致。
- 输入串 = Nova-eval 自带全拼列去空格**连写**（真人连续全拼）。`--sep apostrophe` 在 a/o/e 开头音节前加 `'`（修 `xi'an` 类歧义）。
- 繁体金句直接删除（Nova 有 11 句），不进评测集。

## 数据

- **Nova-eval**（<https://github.com/nova-ime/nova-eval>）：5,736 句 / 23 领域，自带 id/domain/sentence/pinyin/context。
  过滤后 **5,725 句**。TSV sha256 记在 `cases/*.json` 的 `meta` 里。
- 它的 `pinyin` 列是 pypinyin 自动标注，**多音字会标错**（上游 README 自己声明）。本评测直接用该列、不重标，
  所以分数只适合**同口径相对比较**，不是绝对真值。
- `nova_smoke100.json`：按领域分层等距抽 92 句（23 领域 × 4），固定 seed，用于冒烟与回归。
- 这批句子**没有**进过本仓库的训练集（训练数据来自 FineWeb/MNBVC 等，不含 Nova 来源）。

## 目录

```text
evals/rime/                       # 隔离运行时（bin/shared/user 已 gitignore，manifests 入库）
├─ bin/rime.dll                   # librime 1.18.0，复制自 Weasel 0.18.0
├─ shared/                        # Weasel data/ 副本（default.yaml / essay.txt / opencc …）
├─ user/                          # gaboolic/rime-frost @ b3155e53 稀疏 checkout + 评测补丁
├─ manifests/runtime.json         # 版本、sha256、commit、生成时间
├─ cases/                         # 冻结用例（tsv + json）
└─ artifacts/<run>/               # predictions.jsonl / summary.json / run_meta.json

src/che_lm/eval/
├─ metrics.py                     # levenshtein / CER / SER / Wilson CI / 配对 bootstrap
├─ datasets.py                    # Nova TSV 读入、过滤、输入串生成
├─ runner.py                      # 跑后端 → 写产物 → 算汇总
└─ backends/{base,rime}.py        # 后端协议 + librime ctypes 封装

scripts/eval/
├─ setup_rime_runtime.py          # 幂等搭建隔离区
├─ build_cases.py                 # 下载 Nova TSV → 冻结用例
├─ run_eval.py                    # 跑评测
└─ make_report.py                 # 渲染 Markdown 报告（可多组对比）
```

## 复现

在仓库根目录（PowerShell，先 `$env:PYTHONIOENCODING='utf-8'`）：

```powershell
# 1. 搭建隔离区（需 git；首次 clone rime-frost 约 150 MB）
uv run python scripts/eval/setup_rime_runtime.py

# 2. 冻结用例
uv run python scripts/eval/build_cases.py

# 3. 冒烟（92 句，约 10 s；首次部署词典再 +20 s）
uv run python scripts/eval/run_eval.py --cases smoke --run my_smoke

# 4. 全量（5,725 句，set_input 约 5 min；keypress 约 1 h）
uv run python scripts/eval/run_eval.py --cases full --run full_v1
uv run python scripts/eval/run_eval.py --cases full --run full_v1_apos --sep apostrophe

# 5. 报告（入库到 reports/）
uv run python scripts/eval/make_report.py --runs full_v1 full_v1_apos --compare `
    --out reports/rime_eval_v1/report.md

# 单测（metrics / datasets 无依赖；backend 测试在隔离区就位后自动启用）
uv run pytest tests/eval
```

`--run` 对应的 `artifacts/<run>/` 已有结果时拒绝覆盖，换个名字即可。

## 隔离保证与边界

- 所有路径固定在 `evals/rime/` 下；`run_eval.py` 启动前断言 DLL/目录都在仓库内，**不扫描** `Program Files`、**不回退**系统 DLL。
- 已验证：复跑 92 句逐句一致；运行前后系统 `%APPDATA%\Rime` 的 userdb 哈希不变。
- 这是**配置隔离**不是 OS 沙箱：方案里的 Lua 若主动写别处仍有权限。只跑可信方案时足够；不可信方案用 Windows Sandbox。
- 当前只测 `rime_frost` **全拼原版**。你日常用的 `rime_frost_double_pinyin_flypy`（小鹤双拼 + 个人词库）不在本评测内——双拼要另生成编码。

## 已知不可比条件

与 [rime-schema-compare](https://github.com/gaboolic/rime-schema-compare) 的白霜分数**不能直接对照**：语料不同、输入串生成方式不同（它用 pypinyin 现算，本评测用 Nova 冻结列）、它默认注入 `max_homophones=8` 而本评测也注入但其他参数可能有别。要比就用同一套 cases。

与 Nova-eval README 里"开源输入法 A"的分数也**不能直接对照**：那是自然码双拼逐键回放，本评测是全拼连写。

## 后续可接

- `che_lm` 后端：实现 `Backend.predict_one`，复用 `cli_ime.predict()` 的 beam 解码，用同一套 cases 与 metrics 出分。
- 加 `.gram` 语言模型臂：在 `user/` 下放 `rime_frost.custom.yaml` 的 `grammar:` 补丁 + `.gram` 文件，另开 `--run`。
