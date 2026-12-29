import torch
import torch.nn.functional as F

from che_lm.config import CheLMConfig
from che_lm.frontend import FixedAnchorPacker
from che_lm.model import CheLM

# (上文, 拼音音节列表, 目标汉字) —— 故意放同音异义组，检验上下文消歧
SAMPLES = [
    ("二十一", ["shi", "ji"], "世纪"),
    ("理论联系", ["shi", "ji"], "实际"),
    ("现在几点", ["shi", "jian"], "时间"),
    ("这是历史", ["shi", "jian"], "事件"),
    ("需要反复", ["shi", "jian"], "实践"),
    ("画面非常", ["qing", "xi"], "清晰"),
    ("把杯子", ["qing", "xi"], "清洗"),
    ("我今天想去", ["chi", "huo", "guo"], "吃火锅"),
]
IGNORE_ID = -100


def build_vocab(cfg: CheLMConfig) -> dict[str, int]:
    vocab = {
        "[PAD]": cfg.pad_id,
        "[UNK]": cfg.unk_id,
        "[SEP]": cfg.sep_id,
        "[ENG]": cfg.eng_id,
        "[NUM]": cfg.num_id,
    }
    for ctx, py, target in SAMPLES:
        for tok in [*ctx, *py, *target]:
            if tok not in vocab:
                vocab[tok] = len(vocab)
    return vocab


def build_labels(
    targets: list[str], vocab: dict[str, int], max_py_len: int
) -> torch.Tensor:
    rows = []
    for target in targets:
        row = [IGNORE_ID] * max_py_len
        t_ids = [vocab[c] for c in target[:max_py_len]]
        row[: len(t_ids)] = t_ids
        rows.append(row)
    return torch.tensor(rows, dtype=torch.long)  # [B, 16]


def main() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    cfg = CheLMConfig()
    vocab = build_vocab(cfg)
    id_to_token = {i: t for t, i in vocab.items()}

    packer = FixedAnchorPacker(cfg, vocab)
    input_ids, attn_mask = packer.pack_batch([(ctx, py) for ctx, py, _ in SAMPLES])
    labels = build_labels([t for _, _, t in SAMPLES], vocab, cfg.max_py_len)

    # 数据与模型搬上 RTX 5060
    input_ids = input_ids.to(device)
    attn_mask = attn_mask.to(device)
    labels = labels.to(device)

    model = CheLM(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)

    model.train()
    for step in range(1, 201):
        optimizer.zero_grad()                               # 1. 清空上一步梯度
        logits = model(input_ids, attn_mask)                # 2. 前向: [8, 16, 9000]
        loss = F.cross_entropy(
            logits.reshape(-1, cfg.vocab_size),             # [128, 9000]
            labels.reshape(-1),                             # [128]
            ignore_index=IGNORE_ID,
        )                                                   # 3. 计算有效槽位交叉熵
        loss.backward()                                     # 4. 反向传播求梯度
        optimizer.step()                                    # 5. 更新所有权重

        if step == 1 or step % 40 == 0:
            print(f"step {step:3d} | loss = {loss.item():.4f}")

    # 切到推理模式，把 8 句话拿出来验收
    model.eval()
    with torch.no_grad():
        preds = model(input_ids, attn_mask).argmax(dim=-1).cpu()  # [8, 16]

    print("\n--- 推理验收 ---")
    for i, (ctx, py, target) in enumerate(SAMPLES):
        pred_str = "".join(
            id_to_token.get(int(tid), "?") for tid in preds[i, : len(py)]
        )
        tag = "OK" if pred_str == target else "ERR"
        print(f"[{tag}] {ctx:<6} + {' '.join(py):<12} -> {pred_str} (答案: {target})")


if __name__ == "__main__":
    main()