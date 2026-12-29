import argparse
import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

import jieba
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import load_dataset
from opencc import OpenCC
from tqdm import tqdm

from che_lm.vocab import Vocab

OUT_DIR = Path("data/clean_v2")
SHARD_SIZE = 50_000
MIN_CHARS = 24
MAX_CHARS = 200
MAX_RETRIES = 5

SENT_SPLIT_RE = re.compile(r"(?<=[。！？；\n])")
MULTI_SPACE_RE = re.compile(r"[ \t\u3000]+")
URL_OR_EMAIL_RE = re.compile(
    r"(https?://|www\.|@[A-Za-z0-9.-]+\.[A-Za-z]{2,})", re.IGNORECASE
)
CODE_OR_MD_RE = re.compile(
    r"(```|</?[a-z]+>|\|\s*---|\{\s*\"[a-zA-Z_]+\"\s*:)", re.IGNORECASE
)
PII_RE = re.compile(
    r"(?<![0-9A-Za-z])(?:"
    r"1[3-9]\d{9}"  # 大陆手机号
    r"|0\d{2,3}[- ]?\d{7,8}"  # 座机
    r"|\d{17}[\dXx]"  # 18 位身份证
    r"|\d{16,19}"  # 银行卡号
    r")(?![0-9A-Za-z])"
)
BAD_SEP_RE = re.compile(r"[-|_/]")
REPEAT_CHAR_RE = re.compile(r"([^\s.。…])\1{5,}")
# 只针对 WildChat 用户输入的高置信度越狱/违法/成人内容，避免误伤新闻里的正常讨论
CHAT_UNSAFE_RE = re.compile(
    r"(忽略(?:上述|之前|以上|前面|所有).{0,8}(?:指令|提示|规则|设定)"
    r"|无视.{0,8}(?:指令|规则|设定)"
    r"|越狱模式|开发者模式|DAN模式"
    r"|裸聊|约炮|援交|迷奸|幼女|恋童|儿童色情|兽交"
    r"|制毒|制造毒品|炸弹制作|制作炸弹|自杀方法|怎么自杀|如何自杀)",
    re.IGNORECASE,
)
NORMAL_PUNCT = set("，。！？；：、,.")

# 全角数字/字母 -> 半角，保留中文全角标点
FULLWIDTH_TRANS = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
)
VARIANT_TRANS = str.maketrans({"麽": "么", "妳": "你", "牠": "它"})

SPAM_KEYWORDS = (
    "赌球",
    "足彩",
    "博彩",
    "时时彩",
    "六合彩",
    "威尼斯人",
    "澳门赌场",
    "娱乐城",
    "开奖结果",
    "代理加盟",
    "代开发票",
    "办证",
    "成人视频",
    "无码",
    "色情",
    "激情小说",
    "在线观看",
    "百度云下载",
    "迅雷下载",
    "全集免费",
    "竞猜",
    "微信号",
    "加微信",
    "QQ群",
    "淘宝客",
    "返利网",
)
# 仅收高置信港台用词，避免误伤大陆也会使用的“影片、资讯、专案、视窗”
TW_MARKERS = (
    "唬烂",
    "部落格",
    "软体",
    "网路",
    "萤幕",
    "伺服器",
    "滑鼠",
    "记忆体",
    "硬碟",
    "程式码",
    "印表机",
    "随身碟",
    "作业系统",
    "怎麽",
    "什麽",
)

# 歧义词改成明确港台搭配后再拦截（“专案组”“财经资讯”等大陆正常用法放行）
TW_PHRASES = (
    "专案小组",
    "专案经理",
    "专案管理",
    "专案计划",
    "专案企划",
    "专案工程师",
    "资讯科技",
    "资讯工程",
    "资讯安全",
    "资讯系统",
    "资讯管理",
    "资讯产业",
    "资讯教育",
    "资讯传播",
    "程式设计",
    "程式语言",
    "程式开发",
)

# “著”在大陆简体中读 zhu4 的常见词；其余位置按台湾“著”处理（转“着”或丢弃）
ZHU4_WORDS = (
    "著名",
    "著作",
    "显著",
    "著称",
    "卓著",
    "名著",
    "土著",
    "编著",
    "原著",
    "译著",
    "遗著",
    "论著",
    "专著",
    "合著",
    "巨著",
    "新著",
    "拙著",
    "撰著",
    "著书",
    "著述",
    "著者",
    "著录",
    "著译",
    "著文",
    "昭著",
    "彰著",
    "所著",
    "著有",
)


def _compile_keywords(keywords: tuple[str, ...]) -> re.Pattern[str]:
    return re.compile("|".join(re.escape(k) for k in keywords))


SPAM_RE = _compile_keywords(SPAM_KEYWORDS)
TW_RE = _compile_keywords((*TW_MARKERS, *TW_PHRASES))


@dataclass(frozen=True)
class SourceSpec:
    name: str
    repo_id: str
    ratio: float
    config: str | None = None
    data_files: str | None = None
    split: str = "train"
    kind: Literal["text", "wildchat_user"] = "text"


SOURCES: list[SourceSpec] = [
    SourceSpec(
        name="hplt_zh",
        repo_id="HPLT/HPLT2.0_cleaned",
        config="zho_Hans",
        ratio=0.40,
    ),
    SourceSpec(
        name="industry_news",
        repo_id="BAAI/IndustryCorpus2_news_media",
        data_files="chinese/high/*.parquet",
        ratio=0.25,
    ),
    SourceSpec(
        name="industry_tech",
        repo_id="BAAI/IndustryCorpus2_artificial_intelligence_machine_learning",
        # 上游 chinese/high/rank_00011.parquet 被截断（缺少 PAR1 footer），
        # 通配符会先读到坏文件并一直重试；固定只读当前有效的 rank_00012.parquet
        data_files="chinese/high/rank_00012.parquet",
        ratio=0.15,
    ),
    SourceSpec(
        name="wildchat_user",
        repo_id="allenai/WildChat-1M",
        ratio=0.15,
        kind="wildchat_user",
    ),
    SourceSpec(
        name="industry_fin",
        repo_id="BAAI/IndustryCorpus2_finance_economics",
        data_files="chinese/high/*.parquet",
        ratio=0.05,
    ),
]


class BuildState(TypedDict):
    next_shard: int
    done_by_source: dict[str, int]
    skip_rows_by_source: dict[str, int]


def _parse_int_dict(value: object) -> dict[str, int]:
    if not isinstance(value, dict):
        return {}
    result: dict[str, int] = {}
    for key, item in value.items():
        if (
            isinstance(key, str)
            and isinstance(item, int)
            and not isinstance(item, bool)
            and item >= 0
        ):
            result[key] = item
    return result


def load_state(path: Path) -> BuildState:
    """读取并校验断点状态；缺字段时按默认值补齐，格式错误直接报错避免错误续跑。"""
    if not path.exists():
        return {"next_shard": 0, "done_by_source": {}, "skip_rows_by_source": {}}

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取断点状态文件 {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"断点状态文件格式错误（应为 JSON 对象）: {path}")

    raw_next_shard = payload.get("next_shard", 0)
    next_shard = (
        raw_next_shard
        if isinstance(raw_next_shard, int)
        and not isinstance(raw_next_shard, bool)
        and raw_next_shard >= 0
        else 0
    )
    return {
        "next_shard": next_shard,
        "done_by_source": _parse_int_dict(payload.get("done_by_source")),
        "skip_rows_by_source": _parse_int_dict(payload.get("skip_rows_by_source")),
    }


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def zhu4_positions(text: str) -> set[int]:
    positions: set[int] = set()
    for word in ZHU4_WORDS:
        offset = word.index("著")
        start = text.find(word)
        while start != -1:
            positions.add(start + offset)
            start = text.find(word, start + 1)
    return positions


def normalize_zhu_usages(text: str, cc_tw: OpenCC) -> str:
    """把台湾用法的“著(zhe/zhao/zhuo)”改成“着”，保留大陆读 zhu4 的固定词。

    仅采用 OpenCC tw2s 在相同字符位置上给出的“著 -> 着”映射，不整体应用 tw2s，
    避免它把“显著、著名”等词误转成“显着、着名”。
    """
    if "著" not in text:
        return text
    protected = zhu4_positions(text)
    tw_text = cc_tw.convert(text)
    if len(tw_text) != len(text):
        return text
    chars = list(text)
    for i, ch in enumerate(text):
        if ch == "著" and i not in protected and tw_text[i] == "着":
            chars[i] = "着"
    return "".join(chars)


def has_unprotected_zhu(text: str) -> bool:
    if "著" not in text:
        return False
    protected = zhu4_positions(text)
    return any(ch == "著" and i not in protected for i, ch in enumerate(text))


def iter_raw_docs(
    spec: SourceSpec, skip_rows: int = 0
) -> Iterator[tuple[int, list[str]]]:
    """流式读取单个 HF 数据源，按原始行产出 (累计行号, 该行可用文本列表)。"""
    kwargs: dict[str, Any] = {"split": spec.split, "streaming": True}
    if spec.config:
        kwargs["name"] = spec.config
    if spec.data_files:
        kwargs["data_files"] = spec.data_files

    ds = load_dataset(spec.repo_id, **kwargs)
    if skip_rows > 0:
        ds = ds.skip(skip_rows)

    row_idx = skip_rows
    for row in ds:
        row_idx += 1
        if spec.kind == "wildchat_user":
            lang = str(row.get("language") or "")
            if "chinese" not in lang.lower():
                continue
            conv = row.get("conversation") or []
            turns = [
                str(turn.get("content") or "").strip()
                for turn in conv
                if isinstance(turn, dict) and turn.get("role") == "user"
            ]
            # 每条人类提问作为独立文档，避免把多轮不相关提问硬粘在一起
            texts = [text for text in turns if len(text) >= MIN_CHARS]
            if texts:
                yield row_idx, texts
        else:
            text = row.get("text") or row.get("content") or ""
            if isinstance(text, str) and len(text) >= MIN_CHARS:
                yield row_idx, [text]


def is_clean_simplified_doc(
    doc: str,
    cc: OpenCC,
    drop_stats: Counter[str],
    is_user_chat: bool = False,
) -> bool:
    """整篇文档级一票否决：源站如果是港台繁体或明显黑产，整篇丢弃"""
    sample = doc[:1500]
    if SPAM_RE.search(sample):
        drop_stats["doc_spam"] += 1
        return False
    if TW_RE.search(sample):
        drop_stats["doc_tw_marker"] += 1
        return False
    if is_user_chat and CHAT_UNSAFE_RE.search(sample):
        drop_stats["doc_unsafe_chat"] += 1
        return False

    cjk_sample = "".join(ch for ch in sample if is_cjk(ch))
    if len(cjk_sample) < 16:
        drop_stats["doc_low_cjk"] += 1
        return False

    simp = cc.convert(cjk_sample)
    if len(simp) != len(cjk_sample):
        drop_stats["doc_trad"] += 1
        return False
    trad_diff = sum(1 for a, b in zip(cjk_sample, simp) if a != b)
    if trad_diff >= 3 or (trad_diff / len(cjk_sample)) > 0.005:
        drop_stats["doc_trad"] += 1
        return False

    return True


def split_and_clean_segments(
    doc: str,
    valid_hanzi: set[str],
    cc: OpenCC,
    cc_tw: OpenCC,
    drop_stats: Counter[str],
    is_user_chat: bool = False,
) -> list[str]:
    """将通过文档级质检的文本切分成 24..200 字高纯度简体语段"""
    doc = doc.translate(FULLWIDTH_TRANS).translate(VARIANT_TRANS)
    if is_user_chat and CHAT_UNSAFE_RE.search(doc):
        drop_stats["seg_unsafe_chat"] += 1
        return []
    raw_chunks: list[str] = []

    for para in doc.splitlines():
        para = MULTI_SPACE_RE.sub(" ", para).strip()
        if len(para) < MIN_CHARS:
            continue
        if URL_OR_EMAIL_RE.search(para) or CODE_OR_MD_RE.search(para):
            drop_stats["seg_url_or_code"] += 1
            continue
        if PII_RE.search(para):
            drop_stats["seg_pii"] += 1
            continue

        buf = ""
        for sent in SENT_SPLIT_RE.split(para):
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > MAX_CHARS:
                if len(buf) >= MIN_CHARS:
                    raw_chunks.append(buf)
                    buf = ""
                # 超长无句号句按逗号二次切分，实在切不动则舍弃避免硬截断
                sub_buf = ""
                for clause in re.split(r"(?<=[，,])", sent):
                    if len(sub_buf) + len(clause) <= MAX_CHARS:
                        sub_buf += clause
                    else:
                        if MIN_CHARS <= len(sub_buf) <= MAX_CHARS:
                            raw_chunks.append(sub_buf)
                        sub_buf = clause
                if MIN_CHARS <= len(sub_buf) <= MAX_CHARS:
                    raw_chunks.append(sub_buf)
            elif len(buf) + len(sent) <= MAX_CHARS:
                buf += sent
            else:
                if len(buf) >= MIN_CHARS:
                    raw_chunks.append(buf)
                buf = sent
        if len(buf) >= MIN_CHARS:
            raw_chunks.append(buf)

    cleaned: list[str] = []
    for text in raw_chunks:
        n = len(text)
        if n < MIN_CHARS or n > MAX_CHARS:
            continue
        if SPAM_RE.search(text) or TW_RE.search(text):
            drop_stats["seg_spam_or_tw"] += 1
            continue
        if len(BAD_SEP_RE.findall(text)) >= 4 or REPEAT_CHAR_RE.search(text):
            drop_stats["seg_seo_or_repeat"] += 1
            continue

        # 按读音把台湾“著”改成“着”，再做 t2s 零容忍检查；无法确认的残余“著”直接丢弃
        text = normalize_zhu_usages(text, cc_tw)
        if cc.convert(text) != text or has_unprotected_zhu(text):
            drop_stats["seg_trad"] += 1
            continue

        cjk_total = 0
        cjk_in_vocab = 0
        for ch in text:
            if is_cjk(ch):
                cjk_total += 1
                if ch in valid_hanzi:
                    cjk_in_vocab += 1

        # 用户口语中英混排占比略宽容，其余语料卡死高汉字密度
        min_cjk_ratio = 0.55 if is_user_chat else 0.68
        if cjk_total < 16 or (cjk_total / n) < min_cjk_ratio:
            drop_stats["seg_low_cjk"] += 1
            continue
        if (cjk_in_vocab / cjk_total) < 0.985:
            drop_stats["seg_high_unk"] += 1
            continue

        punct_cnt = sum(1 for ch in text if ch in NORMAL_PUNCT)
        if not is_user_chat and n >= 55 and punct_cnt == 0:
            drop_stats["seg_no_punct"] += 1
            continue
        if (punct_cnt / n) > 0.25:
            drop_stats["seg_too_much_punct"] += 1
            continue

        # Jieba 单字碎片率拦截（干掉乱码与 SEO 关键词堆砌）
        cjk_runs = re.findall(r"[\u4e00-\u9fff]+", text)
        single_chars = 0
        for run in cjk_runs:
            for w in jieba.lcut(run, HMM=True):
                if len(w) == 1:
                    single_chars += 1
        if cjk_total >= 20 and (single_chars / cjk_total) > 0.58:
            drop_stats["seg_fragmented"] += 1
            continue

        cleaned.append(text)
    return cleaned


def flush_shard(
    out_dir: Path, shard_idx: int, texts: list[str], sources: list[str]
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = out_dir / f"shard_{shard_idx:04d}.parquet.tmp"
    final_path = out_dir / f"shard_{shard_idx:04d}.parquet"
    table = pa.table({"text": texts, "source": sources})
    pq.write_table(table, tmp_path, compression="zstd")
    tmp_path.replace(final_path)
    return final_path


def load_existing_shards(
    out_dir: Path,
) -> tuple[set[bytes], Counter[str], list[int]]:
    """流式读取已有分片，恢复去重哈希、各源真实条数与已有分片编号。"""
    hashes: set[bytes] = set()
    source_counts: Counter[str] = Counter()
    shard_ids: list[int] = []
    for p in sorted(out_dir.glob("shard_*.parquet")):
        try:
            shard_ids.append(int(p.stem.removeprefix("shard_")))
        except ValueError:
            pass
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=8192, columns=["text", "source"]):
            texts = batch.column("text").to_pylist()
            sources = batch.column("source").to_pylist()
            for text, source in zip(texts, sources):
                if not isinstance(text, str):
                    continue
                digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
                hashes.add(digest)
                source_counts[str(source)] += 1
    return hashes, source_counts, shard_ids


def main() -> None:
    parser = argparse.ArgumentParser(
        description="纯 CPU/磁盘流式构建 V2 开源合规简体中文语料库"
    )
    parser.add_argument(
        "--target",
        type=int,
        default=2_000_000,
        help="目标干净语段总数",
    )
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--vocab", default="data/vocab.json")
    parser.add_argument(
        "--sources", nargs="*", default=None, help="仅跑指定源名称，留空则跑全部 5 源"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="连通性自检：每个源只抓 3 条清洗后的样本打印，不写盘",
    )
    args = parser.parse_args()

    jieba.initialize()
    cc = OpenCC("t2s")
    cc_tw = OpenCC("tw2s")
    vocab = Vocab.load(args.vocab)
    valid_hanzi = {tok for tok in vocab.id_to_token if len(tok) == 1 and is_cjk(tok)}

    active_specs = (
        [s for s in SOURCES if s.name in set(args.sources)]
        if args.sources
        else list(SOURCES)
    )
    assert active_specs, f"未匹配到有效数据源，可选: {[s.name for s in SOURCES]}"

    # 1. 连通性与抽样自检模式
    if args.dry_run:
        print("=== Dry-Run 自检：验证 5 个数据源连通性与清洗效果 ===")
        for spec in active_specs:
            is_chat = spec.kind == "wildchat_user"
            print(
                f"\n[{spec.name}] repo={spec.repo_id} config={spec.config} files={spec.data_files}"
            )
            drops: Counter[str] = Counter()
            got = 0
            try:
                for _, docs in iter_raw_docs(spec):
                    for doc in docs:
                        if not is_clean_simplified_doc(
                            doc, cc, drops, is_user_chat=is_chat
                        ):
                            continue
                        segs = split_and_clean_segments(
                            doc,
                            valid_hanzi,
                            cc,
                            cc_tw,
                            drops,
                            is_user_chat=is_chat,
                        )
                        for seg in segs:
                            got += 1
                            print(
                                f"  ({got}) {seg[:80]}{'...' if len(seg) > 80 else ''}"
                            )
                            if got >= 3:
                                break
                        if got >= 3:
                            break
                    if got >= 3:
                        break
            except Exception as e:
                print(f"  [失败] {type(e).__name__}: {e}")
            if drops:
                top = ", ".join(f"{k}={v}" for k, v in drops.most_common(5))
                print(f"  过滤统计: {top}")
        return

    # 2. 正式抓取 + 断点续跑
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_dir / "state.json"
    state = load_state(state_path)

    print("正在从已有分片恢复去重索引与进度...")
    seen_hashes, shard_counts, existing_shard_ids = load_existing_shards(out_dir)
    print(f"已恢复 {len(seen_hashes):,} 条已有记录。")

    # 防止 state.json 缺失/落后时从 0 开始覆盖已有分片
    next_shard: int = max(state["next_shard"], max(existing_shard_ids, default=-1) + 1)
    # 以分片真实内容为准恢复各源计数；state 仅用于恢复行号并检测旧版本的不一致状态
    done_by_source: Counter[str] = Counter(shard_counts)
    flushed_done_by_source: Counter[str] = Counter(shard_counts)
    persisted_skip: dict[str, int] = dict(state["skip_rows_by_source"])

    # 旧版/异常退出可能让 state 计数领先于真实落盘数据：若不一致，从 0 重扫该源（hash 去重兜底）
    for spec in SOURCES:
        state_done = int(state["done_by_source"].get(spec.name, 0))
        actual_done = int(shard_counts.get(spec.name, 0))
        if state_done != actual_done:
            if state_done or actual_done:
                tqdm.write(
                    f"[修复] {spec.name} state 计数 {state_done:,} 与已落盘 {actual_done:,} "
                    "不一致，将从第 0 行重扫（已有语段自动去重）"
                )
            persisted_skip[spec.name] = 0

    total_ratio = sum(s.ratio for s in active_specs)
    shard_texts: list[str] = []
    shard_sources: list[str] = []
    # 仅在整行处理完后更新，state 里的 skip 只指向可安全跳过的最后一行
    completed_row_by_source: dict[str, int] = {}
    drop_stats: Counter[str] = Counter()

    def save_state() -> None:
        payload: BuildState = {
            "next_shard": next_shard,
            "done_by_source": dict(flushed_done_by_source),
            "skip_rows_by_source": dict(persisted_skip),
        }
        tmp_path = out_dir / "state.json.tmp"
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        tmp_path.replace(state_path)

    def maybe_flush(force: bool = False) -> None:
        nonlocal next_shard
        if len(shard_texts) >= SHARD_SIZE or (force and shard_texts):
            pending_counts: Counter[str] = Counter(shard_sources)
            saved = flush_shard(out_dir, next_shard, shard_texts, shard_sources)
            mb = saved.stat().st_size / (1024 * 1024)
            tqdm.write(f"[落盘] {saved.name} ({len(shard_texts):,} 条, {mb:.1f} MB)")
            shard_texts.clear()
            shard_sources.clear()
            flushed_done_by_source.update(pending_counts)
            persisted_skip.update(completed_row_by_source)
            next_shard += 1
            save_state()

    try:
        for spec in active_specs:
            quota = int(round(args.target * (spec.ratio / total_ratio)))
            already = int(done_by_source.get(spec.name, 0))
            if already >= quota:
                print(f"[{spec.name}] 已完成 {already:,}/{quota:,}，跳过。")
                continue

            is_chat = spec.kind == "wildchat_user"
            initial_skip = int(persisted_skip.get(spec.name, 0))
            skip_rows = initial_skip
            retry_count = 0
            pbar = tqdm(
                total=quota, initial=already, desc=f"{spec.name:<15}", unit="seg"
            )

            while already < quota:
                try:
                    for row_idx, docs in iter_raw_docs(spec, skip_rows=skip_rows):
                        retry_count = 0
                        row_fully_processed = True
                        for doc_i, doc in enumerate(docs):
                            if not is_clean_simplified_doc(
                                doc, cc, drop_stats, is_user_chat=is_chat
                            ):
                                continue
                            segs = split_and_clean_segments(
                                doc,
                                valid_hanzi,
                                cc,
                                cc_tw,
                                drop_stats,
                                is_user_chat=is_chat,
                            )
                            for seg_i, seg in enumerate(segs):
                                digest = hashlib.blake2b(
                                    seg.encode("utf-8"), digest_size=8
                                ).digest()
                                if digest in seen_hashes:
                                    drop_stats["dup"] += 1
                                    continue
                                seen_hashes.add(digest)
                                shard_texts.append(seg)
                                shard_sources.append(spec.name)
                                already += 1
                                done_by_source[spec.name] += 1
                                pbar.update(1)
                                if already >= quota:
                                    # 仅当这恰好是本行最后一段时才算整行处理完
                                    row_fully_processed = (
                                        doc_i == len(docs) - 1
                                        and seg_i == len(segs) - 1
                                    )
                                    break
                            if already >= quota:
                                break
                        # 配额在行内（如 WildChat 一行多轮）提前达到时，不跳过该行剩余内容：
                        # skip 只推进到上一行，未来提高 target 重新续跑时靠 hash 去重补齐。
                        completed_row_by_source[spec.name] = (
                            row_idx if row_fully_processed else max(0, row_idx - 1)
                        )
                        maybe_flush(force=False)
                        if already >= quota:
                            break
                    # 数据源已遍历完毕
                    break
                except KeyboardInterrupt:
                    raise
                except Exception as e:
                    retry_count += 1
                    if retry_count > MAX_RETRIES:
                        raise RuntimeError(
                            f"{spec.name} 连续 {MAX_RETRIES} 次重试仍失败: "
                            f"{type(e).__name__}: {e}"
                        ) from e
                    wait_seconds = min(60, 5 * (2 ** (retry_count - 1)))
                    skip_rows = int(
                        completed_row_by_source.get(spec.name, initial_skip)
                    )
                    tqdm.write(
                        f"[警告] {spec.name} 读取异常 ({type(e).__name__}: {e})，"
                        f"{wait_seconds} 秒后从第 {skip_rows} 行重试 "
                        f"({retry_count}/{MAX_RETRIES})..."
                    )
                    time.sleep(wait_seconds)

            pbar.close()
            # 源结束强制落盘并保存进度，state 永远不领先于真实分片
            maybe_flush(force=True)
            persisted_skip.update(completed_row_by_source)
            save_state()
    except KeyboardInterrupt:
        print("\n收到中断信号，正在安全落盘已缓冲的数据...")
        maybe_flush(force=True)
        persisted_skip.update(completed_row_by_source)
        save_state()
        print("进度已保存，下次直接重跑同一命令即可无缝续跑。")
        return
    except Exception:
        # 致命错误同样先落盘当前缓冲，保证 state 只记录已持久化数据
        maybe_flush(force=True)
        persisted_skip.update(completed_row_by_source)
        save_state()
        raise

    maybe_flush(force=True)
    persisted_skip.update(completed_row_by_source)
    save_state()

    total_kept = sum(done_by_source.values())
    total_mb = sum(p.stat().st_size for p in out_dir.glob("shard_*.parquet")) / (
        1024 * 1024
    )
    print("\n" + "=" * 72)
    print(
        f"V2 纯净文本语料库构建完成！总语段: {total_kept:,} | 总磁盘占用: {total_mb:.1f} MB"
    )
    for k, v in done_by_source.items():
        print(f"  数据源 [{k:<15}]: {v:8,d} 条")
    print("主要过滤原因 Top-8:")
    for k, v in drop_stats.most_common(8):
        print(f"  淘汰   [{k:<18}]: {v:8,d}")


if __name__ == "__main__":
    main()
