import argparse
import dataclasses
from collections import Counter, defaultdict

import torch
from torch.utils.data import DataLoader

from che_lm.config import CheLMConfig
from che_lm.dataset import IGNORE_ID, PinyinDataset
from che_lm.loss import CheLMLoss
from che_lm.model import CheLM
from che_lm.vocab import Vocab

# 声母集合（用于识别纯简拼/半码）
INITIALS = {
    "b",
    "p",
    "m",
    "f",
    "d",
    "t",
    "n",
    "l",
    "g",
    "k",
    "h",
    "j",
    "q",
    "x",
    "zh",
    "ch",
    "sh",
    "r",
    "z",
    "c",
    "s",
    "y",
    "w",
}

# 标准汉语全拼音节表
FULL_PINYIN = set(
    (
        "a ai an ang ao e ei en eng er o ou "
        "ba bai ban bang bao bei ben beng bi bian biao bie bin bing bo bu "
        "pa pai pan pang pao pei pen peng pi pian piao pie pin ping po pou pu "
        "ma mai man mang mao me mei men meng mi mian miao mie min ming miu mo mou mu "
        "fa fan fang fei fen feng fo fou fu "
        "da dai dan dang dao de dei den deng di dia dian diao die ding diu dong dou du duan dui dun duo "
        "ta tai tan tang tao te tei teng ti tian tiao tie ting tong tou tu tuan tui tun tuo "
        "na nai nan nang nao ne nei nen neng ni nian niang niao nie nin ning niu nong nou nu nuan nun nuo nv nve nü nüe "
        "la lai lan lang lao le lei leng li lia lian liang liao lie lin ling liu lo long lou lu luan lun luo lv lve lü lüe "
        "ga gai gan gang gao ge gei gen geng gong gou gu gua guai guan guang gui gun guo "
        "ka kai kan kang kao ke kei ken keng kong kou ku kua kuai kuan kuang kui kun kuo "
        "ha hai han hang hao he hei hen heng hong hou hu hua huai huan huang hui hun huo "
        "ji jia jian jiang jiao jie jin jing jiong jiu ju juan jue jun "
        "qi qia qian qiang qiao qie qin qing qiong qiu qu quan que qun "
        "xi xia xian xiang xiao xie xin xing xiong xiu xu xuan xue xun "
        "zha zhai zhan zhang zhao zhe zhei zhen zheng zhi zhong zhou zhu zhua zhuai zhuan zhuang zhui zhun zhuo "
        "cha chai chan chang chao che chen cheng chi chong chou chu chua chuai chuan chuang chui chun chuo "
        "sha shai shan shang shao she shei shen sheng shi shou shu shua shuai shuan shuang shui shun shuo "
        "ran rang rao re ren reng ri rong rou ru rua ruan rui run ruo "
        "za zai zan zang zao ze zei zen zeng zi zong zou zu zuan zui zun zuo "
        "ca cai can cang cao ce cen ceng ci cong cou cu cuan cui cun cuo "
        "sa sai san sang sao se sen seng si song sou su suan sui sun suo "
        "ya yan yang yao ye yi yin ying yo yong you yu yuan yue yun "
        "wa wai wan wang wei wen weng wo wu"
    ).split()
)


def classify_input_type(py_tokens: list[str]) -> str:
    if not py_tokens:
        return "other"
    if all(t in FULL_PINYIN for t in py_tokens):
        return "full_pinyin"
    if all(t in INITIALS for t in py_tokens):
        return "pure_shorthand"
    return "mixed_or_partial"


def length_bucket(n: int) -> str:
    if n <= 3:
        return "1-3字"
    if n <= 6:
        return "4-6字"
    if n <= 10:
        return "7-10字"
    return "11-16字"


class BucketStats:
    def __init__(self) -> None:
        self.char_ok1 = 0
        self.char_ok3 = 0
        self.char_ok5 = 0
        self.char_tot = 0
        self.sent_ok1 = 0
        self.sent_ok3 = 0
        self.sent_ok5 = 0
        self.sent_tot = 0

    def update(
        self,
        c1: int,
        c3: int,
        c5: int,
        ct: int,
        s1: bool,
        s3: bool,
        s5: bool,
    ) -> None:
        self.char_ok1 += c1
        self.char_ok3 += c3
        self.char_ok5 += c5
        self.char_tot += ct
        self.sent_ok1 += int(s1)
        self.sent_ok3 += int(s3)
        self.sent_ok5 += int(s5)
        self.sent_tot += 1

    def format_row(self, name: str) -> str:
        ct = max(1, self.char_tot)
        st = max(1, self.sent_tot)
        return (
            f"{name:<18} | 句数={self.sent_tot:6d} "
            f"| Char@1={self.char_ok1 / ct * 100:5.2f}% @3={self.char_ok3 / ct * 100:5.2f}% @5={self.char_ok5 / ct * 100:5.2f}% "
            f"| Sent@1={self.sent_ok1 / st * 100:5.2f}% Upper@3={self.sent_ok3 / st * 100:5.2f}% Upper@5={self.sent_ok5 / st * 100:5.2f}%"
        )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="checkpoints/best.pt")
    parser.add_argument("--val-pt", default="data/val.pt")
    parser.add_argument("--vocab", default="data/vocab.json")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=0, help="0 表示跑完整验证集")
    parser.add_argument("--num-cases", type=int, default=10, help="每类打印的错句条数")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    vocab = Vocab.load(args.vocab)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    valid_fields = {f.name for f in dataclasses.fields(CheLMConfig)}
    cfg_dict = {k: v for k, v in ckpt["config"].items() if k in valid_fields}
    cfg = CheLMConfig(**cfg_dict)

    model = CheLM(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    criterion = CheLMLoss(vocab).to(device)
    val_ds = PinyinDataset(args.val_pt, cfg, vocab, is_train=False)
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2
    )

    py_start = cfg.sep_pos + 1
    overall = BucketStats()
    by_ctx: dict[str, BucketStats] = defaultdict(BucketStats)
    by_type: dict[str, BucketStats] = defaultdict(BucketStats)
    by_len: dict[str, BucketStats] = defaultdict(BucketStats)
    by_type_ctx: dict[str, BucketStats] = defaultdict(BucketStats)

    err_count_dist: Counter[int] = Counter()
    confusions: Counter[tuple[str, str]] = Counter()
    # 分组保存典型错句
    sample_cases: dict[str, list[str]] = defaultdict(list)

    seen = 0
    for input_ids, attn_mask, labels, _src in val_loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        py_ids = input_ids[:, py_start:]

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(input_ids, attn_mask)

        masked_logits = criterion.apply_homophone_mask(logits.float(), py_ids)
        top_vals, top_ids = masked_logits.topk(5, dim=-1)  # [B, 16, 5]

        # 转回 CPU 做逐句切片分析
        input_ids_cpu = input_ids.cpu()
        py_ids_cpu = py_ids.cpu()
        labels_cpu = labels.cpu()
        top_ids_cpu = top_ids.cpu()
        top_vals_cpu = top_vals.cpu()

        bsz = labels_cpu.size(0)
        for b in range(bsz):
            if args.max_samples > 0 and seen >= args.max_samples:
                break

            valid_mask = labels_cpu[b] != IGNORE_ID
            valid_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1).tolist()
            if not valid_idx:
                continue
            seen += 1

            # 上文与拼音
            ctx_ids = [
                int(t) for t in input_ids_cpu[b, : cfg.sep_pos] if int(t) != cfg.pad_id
            ]
            has_ctx = len(ctx_ids) > 0
            ctx_key = "with_ctx" if has_ctx else "zero_ctx"

            py_toks = [
                vocab.decode(int(py_ids_cpu[b, i])).lower().strip() for i in valid_idx
            ]
            in_type = classify_input_type(py_toks)
            len_key = length_bucket(len(valid_idx))

            # 逐槽位统计 Top-1 / Top-3 / Top-5
            c1 = c3 = c5 = 0
            wrong_positions: list[int] = []
            for pos in valid_idx:
                gt_id = int(labels_cpu[b, pos])
                t5 = top_ids_cpu[b, pos].tolist()
                if t5[0] == gt_id:
                    c1 += 1
                    c3 += 1
                    c5 += 1
                else:
                    wrong_positions.append(pos)
                    confusions[(vocab.decode(gt_id), vocab.decode(t5[0]))] += 1
                    if gt_id in t5[:3]:
                        c3 += 1
                        c5 += 1
                    elif gt_id in t5:
                        c5 += 1

            ct = len(valid_idx)
            s1 = c1 == ct
            s3 = c3 == ct
            s5 = c5 == ct

            overall.update(c1, c3, c5, ct, s1, s3, s5)
            by_ctx[ctx_key].update(c1, c3, c5, ct, s1, s3, s5)
            by_type[in_type].update(c1, c3, c5, ct, s1, s3, s5)
            by_len[len_key].update(c1, c3, c5, ct, s1, s3, s5)
            by_type_ctx[f"{in_type}+{ctx_key}"].update(c1, c3, c5, ct, s1, s3, s5)

            if not s1:
                err_count_dist[len(wrong_positions)] += 1
                case_bucket = f"{in_type}_{ctx_key}"
                if len(sample_cases[case_bucket]) < args.num_cases:
                    ctx_str = (
                        "".join(vocab.decode(t) for t in ctx_ids[-16:]) or "(无上文)"
                    )
                    gt_str = "".join(
                        vocab.decode(int(labels_cpu[b, i])) for i in valid_idx
                    )
                    pred_str = "".join(
                        vocab.decode(int(top_ids_cpu[b, i, 0])) for i in valid_idx
                    )

                    # 打印前 3 个错位的 Top-3 候选及近似概率（在 Top-5 内的相对概率）
                    details = []
                    for pos in wrong_positions[:3]:
                        gt_c = vocab.decode(int(labels_cpu[b, pos]))
                        py_c = vocab.decode(int(py_ids_cpu[b, pos]))
                        vals = top_vals_cpu[b, pos]
                        valid_cand = vals > -1e4
                        probs = torch.softmax(vals[valid_cand], dim=-1).tolist()
                        ids_ok = top_ids_cpu[b, pos][valid_cand].tolist()
                        cand_str = "/".join(
                            f"{vocab.decode(cid)}({p:.2f})"
                            for cid, p in zip(ids_ok[:3], probs[:3])
                        )
                        details.append(f"[{py_c}:真={gt_c} 候={cand_str}]")

                    sample_cases[case_bucket].append(
                        f"  上文: {ctx_str}\n"
                        f"  拼音: {' '.join(py_toks)}\n"
                        f"  真值: {gt_str} | 预测: {pred_str} (错{len(wrong_positions)}字)\n"
                        f"  错位: {' '.join(details)}"
                    )

        if args.max_samples > 0 and seen >= args.max_samples:
            break

    print("=" * 105)
    print(
        f"Checkpoint: {args.ckpt} | Step: {ckpt.get('global_step', '?')} | 评测样本数: {seen:,}"
    )
    print("=" * 105)
    print(overall.format_row("ALL"))

    print("\n--- 按上下文 ---")
    for k in ["with_ctx", "zero_ctx"]:
        if k in by_ctx:
            print(by_ctx[k].format_row(k))

    print("\n--- 按输入形态 ---")
    for k in ["full_pinyin", "mixed_or_partial", "pure_shorthand"]:
        if k in by_type:
            print(by_type[k].format_row(k))

    print("\n--- 按 输入形态 × 上下文 ---")
    for k in sorted(by_type_ctx.keys()):
        print(by_type_ctx[k].format_row(k))

    print("\n--- 按目标句长 ---")
    for k in ["1-3字", "4-6字", "7-10字", "11-16字"]:
        if k in by_len:
            print(by_len[k].format_row(k))

    total_err_sents = sum(err_count_dist.values())
    print(f"\n--- 错句的单句错字数分布 (总错句数={total_err_sents:,}) ---")
    for k in [1, 2, 3]:
        cnt = err_count_dist[k]
        print(f"  仅错 {k} 字: {cnt:6d} ({cnt / max(1, total_err_sents) * 100:5.2f}%)")
    cnt_4p = sum(v for k, v in err_count_dist.items() if k >= 4)
    print(f"  错 >=4 字: {cnt_4p:6d} ({cnt_4p / max(1, total_err_sents) * 100:5.2f}%)")

    print("\n--- 高频混淆字对 Top-20 (真值 -> 误判) ---")
    pairs = [f"{g}->{p}({c})" for (g, p), c in confusions.most_common(20)]
    for i in range(0, len(pairs), 5):
        print("  " + " | ".join(pairs[i : i + 5]))

    print("\n--- 典型错句抽样 ---")
    for bucket in [
        "full_pinyin_with_ctx",
        "full_pinyin_zero_ctx",
        "mixed_or_partial_with_ctx",
        "pure_shorthand_with_ctx",
    ]:
        if bucket in sample_cases:
            print(f"\n[{bucket}]")
            for idx, line in enumerate(sample_cases[bucket], start=1):
                print(f"({idx})\n{line}")


if __name__ == "__main__":
    main()
