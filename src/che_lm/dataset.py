import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from che_lm.config import CheLMConfig
from che_lm.vocab import Vocab

IGNORE_ID = -100

FLAG_WORD_START = 1 << 0
FLAG_WORD_END = 1 << 1
FLAG_CLAUSE_START = 1 << 2

# 整句输入桶：拼音长度落在 [LONG_END_MIN, max_py_len] 的完整词尾，训练集按 long_end_prob 优先选
LONG_END_MIN = 13

INITIAL_SET = {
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


def build_syl_to_initial(vocab: Vocab) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for syl_id in vocab.syl_to_char_ids:
        syl = vocab.decode(syl_id)
        if syl in INITIAL_SET:
            continue
        if len(syl) >= 2 and syl[:2] in ("zh", "ch", "sh"):
            init = syl[:2]
        elif syl and syl[0] in INITIAL_SET:
            init = syl[0]
        else:
            continue
        init_id = vocab.token_to_id.get(init)
        if init_id is not None:
            mapping[syl_id] = init_id
    return mapping


class PinyinDataset(Dataset):
    """
    真实打字分布对齐版 Dataset：
    - 拼音起点 t_start 严格落在词首（消除“副副的面具 / 赔|率”）
    - 零上文 (c=0) 仅在分句首触发（消除无上文考“了美”）
    - 验证集 100% 落在完整词尾；训练集 85% 完整词尾 + 15% 词中瞬态
    - 训练集额外以 long_end_prob 选 13..max_py_len 字的整句完整词尾（验证集不启用）
    """

    def __init__(
        self,
        pt_path: str | Path,
        cfg: CheLMConfig,
        vocab: Vocab,
        is_train: bool = True,
        zero_ctx_prob: float = 0.20,
        mid_word_end_prob: float = 0.15,
        jianpin_prob: float = 0.15,
        half_tail_prob: float = 0.10,
        long_end_prob: float = 0.0,
    ) -> None:
        super().__init__()
        data = torch.load(pt_path, weights_only=True)
        self.char_ids: torch.Tensor = data["char_ids"]  # int16 [N]
        self.syl_ids: torch.Tensor = data["syl_ids"]  # int16 [N]
        self.flags: torch.Tensor | None = data.get("flags")  # uint8 [N]
        self.offsets: torch.Tensor = data["offsets"]  # int64 [M + 1]
        # v2 起每个语段带来源 id 与文档哈希；旧 .pt 没有这两列时来源记 0（unknown）
        row_source: torch.Tensor | None = data.get("row_source")
        self.row_source = (
            row_source
            if row_source is not None
            else torch.zeros(len(self.offsets) - 1, dtype=torch.uint8)
        )
        self.source_names: list[str] = list(data.get("source_names") or ["unknown"])

        self.cfg = cfg
        self.is_train = is_train
        self.zero_ctx_prob = zero_ctx_prob
        self.mid_word_end_prob = mid_word_end_prob
        self.jianpin_prob = jianpin_prob
        self.half_tail_prob = half_tail_prob
        self.long_end_prob = long_end_prob
        self.syl_to_init = build_syl_to_initial(vocab)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rng = random if self.is_train else random.Random(idx + 2026)

        p_start = int(self.offsets[idx])
        p_end = int(self.offsets[idx + 1])
        c_list = self.char_ids[p_start:p_end].tolist()
        s_list = self.syl_ids[p_start:p_end].tolist()
        n = len(s_list)

        if self.flags is not None:
            f_list = self.flags[p_start:p_end].tolist()
        else:
            # 兼容旧版未带 flags 的 .pt
            f_list = [FLAG_WORD_START | FLAG_WORD_END | FLAG_CLAUSE_START] * n

        # 1. 收集所有合法的『词首起点』，并记录它向后最多能连续延伸到哪里 (run_end)
        #    同时区分『分句首起点』(适合 zero_ctx) 与『句中词首起点』(适合 with_ctx)
        clause_starts: list[tuple[int, int]] = []
        any_starts: list[tuple[int, int]] = []

        i = 0
        while i < n:
            if s_list[i] != 0:
                r_end = i + 1
                while r_end < n and s_list[r_end] != 0:
                    r_end += 1
                for pos in range(i, r_end):
                    if f_list[pos] & FLAG_WORD_START:
                        # 尽量优先至少有 2 字可选的起点
                        any_starts.append((pos, r_end))
                        if f_list[pos] & FLAG_CLAUSE_START:
                            clause_starts.append((pos, r_end))
                i = r_end
            else:
                i += 1

        if not any_starts:
            return self[(idx + 1) % len(self)]

        # 2. 决定本条样本是否为『冷启动零上文』，并据此挑选 t_start
        want_zero_ctx = rng.random() < self.zero_ctx_prob
        if want_zero_ctx and clause_starts:
            pool = [p for p in clause_starts if p[1] - p[0] >= 2] or clause_starts
            t_start, r_end = rng.choice(pool)
        else:
            # 有上文样本优先选 t_start > 0 且剩余长度 >= 2 的词首
            with_ctx_pool = [p for p in any_starts if p[0] > 0 and p[1] - p[0] >= 2]
            pool = with_ctx_pool or [p for p in any_starts if p[1] - p[0] >= 2] or any_starts
            t_start, r_end = rng.choice(pool)

        # 3. 确定合法终点 t_end（主攻完整词尾，贴近真实整词/整句上屏）
        max_end = min(r_end, t_start + self.cfg.max_py_len)
        complete_ends = [
            end for end in range(t_start + 1, max_end + 1) if f_list[end - 1] & FLAG_WORD_END
        ]

        use_partial_end = self.is_train and (rng.random() < self.mid_word_end_prob)
        if complete_ends and not use_partial_end:
            # 训练集先按 long_end_prob 抽整句桶（13 字以上），否则重点加权 2..12 字短语/分句
            long_ends = [e for e in complete_ends if e - t_start >= LONG_END_MIN]
            if self.is_train and long_ends and rng.random() < self.long_end_prob:
                t_end = rng.choice(long_ends)
            else:
                mid_ends = [e for e in complete_ends if 2 <= (e - t_start) <= 12]
                if mid_ends and rng.random() < 0.85:
                    t_end = rng.choice(mid_ends)
                else:
                    t_end = rng.choice(complete_ends)
        else:
            # 少量词中截断，保持用户打到一半时的实时预览体验
            t_end = rng.randint(t_start + 1, max_end)

        m = t_end - t_start

        # 4. 确定上文长度 c（只在分句首清零；截断上文时也尽量对齐到分句首/词首）
        avail_ctx = min(t_start, self.cfg.max_ctx_len)
        if avail_ctx == 0 or (want_zero_ctx and (f_list[t_start] & FLAG_CLAUSE_START)):
            c = 0
        elif rng.random() < 0.75:
            c = avail_ctx
        else:
            min_left = t_start - avail_ctx
            ctx_breaks = [
                p
                for p in range(min_left, t_start)
                if f_list[p] & (FLAG_CLAUSE_START | FLAG_WORD_START)
            ]
            if ctx_breaks:
                c = t_start - rng.choice(ctx_breaks)
            else:
                c = rng.randint(1, avail_ctx)

        ctx_ids = c_list[t_start - c : t_start]
        py_ids = s_list[t_start:t_end]
        target_ids = c_list[t_start:t_end]

        # 5. 在线输入形态增强（仅训练集）
        if self.is_train:
            if rng.random() < self.jianpin_prob:
                if rng.random() < 0.5:
                    py_ids: list[int] = [self.syl_to_init.get(s, s) for s in py_ids]
                else:
                    py_ids = [
                        self.syl_to_init.get(s, s) if rng.random() < 0.5 else s for s in py_ids
                    ]

            if rng.random() < self.half_tail_prob:
                py_ids[-1] = self.syl_to_init.get(py_ids[-1], py_ids[-1])

        # 6. 固定 96 槽位打包：0..62 上文、63 SEP、64..95 拼音
        cfg = self.cfg
        input_ids = [cfg.pad_id] * cfg.seq_len
        if c > 0:
            input_ids[cfg.max_ctx_len - c : cfg.max_ctx_len] = ctx_ids
        input_ids[cfg.sep_pos] = cfg.sep_id
        input_ids[cfg.sep_pos + 1 : cfg.sep_pos + 1 + m] = py_ids

        attn_mask = [0.0 if tid != cfg.pad_id else cfg.mask_value for tid in input_ids]
        labels = [IGNORE_ID] * cfg.max_py_len
        labels[:m] = target_ids

        source_id = torch.tensor(int(self.row_source[idx]), dtype=torch.long)
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(attn_mask, dtype=torch.float32).view(1, 1, cfg.seq_len),
            torch.tensor(labels, dtype=torch.long),
            source_id,
        )
