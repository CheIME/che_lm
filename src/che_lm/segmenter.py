import re

from che_lm.vocab import Vocab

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

SPLIT_RE = re.compile(r"[\s']+")


class PinyinSegmenter:
    """
    轻量 DAG 拼音切分器：
    - 带空格/撇号输入（如 "shi ji" / "xi'an"）：直接按显式边界切分
    - 连续字母输入（如 "fangan" / "wmqchg" / "xiedaim"）：DP 找出 Top-K 合法音节路径
    """

    def __init__(self, vocab: Vocab, max_len: int = 16) -> None:
        self.max_len = max_len
        all_syls = {vocab.decode(sid) for sid in vocab.syl_to_char_ids}
        self.initials = all_syls & INITIAL_SET
        self.full_syls = all_syls - INITIAL_SET

    def segment(self, raw: str, top_k: int = 3) -> list[tuple[list[str], float]]:
        text = raw.strip().lower().replace("ü", "v")
        if not text:
            return []

        # 显式分隔符：尊重用户手动切分
        if " " in text or "'" in text:
            parts = [p for p in SPLIT_RE.split(text) if p][: self.max_len]
            if parts and all(p in self.full_syls or p in self.initials for p in parts):
                return [(parts, 0.0)]
            return []

        if not text.isalpha():
            return []

        n = len(text)
        # dp[i] 存到达位置 i 的 Top-K 路径: (累计切分分, 音节列表)
        dp: list[list[tuple[float, list[str]]]] = [[] for _ in range(n + 1)]
        dp[0] = [(0.0, [])]

        for i in range(n):
            if not dp[i]:
                continue
            max_j = min(n, i + 6)  # 汉语最长音节为 6 字母 (zhuang / chuang / shuang)
            for j in range(i + 1, max_j + 1):
                piece = text[i:j]
                if piece in self.full_syls:
                    step_score = -1.0
                elif piece in self.initials:
                    if j == n:
                        # 末尾单声母按半码处理（如 xiedaim），惩罚较轻
                        step_score = -1.5
                    else:
                        # 声母退化（简拼），优先把 zh/ch/sh 当整体而不是拆成两字母
                        step_score = -2.8 if len(piece) == 2 else -3.0
                else:
                    continue

                for prev_score, prev_path in dp[i]:
                    if len(prev_path) >= self.max_len:
                        continue
                    dp[j].append((prev_score + step_score, [*prev_path, piece]))

            # 剪枝：每个中间节点只保留分数最高的几条路径
            for j in range(i + 1, max_j + 1):
                if len(dp[j]) > top_k * 2:
                    dp[j].sort(key=lambda item: item[0], reverse=True)
                    dp[j] = dp[j][: top_k * 2]

        if not dp[n]:
            return []

        dp[n].sort(key=lambda item: item[0], reverse=True)
        best_score = dp[n][0][0]

        # 剪掉明显离谱的乱拆路径（保留如 xian vs xi'an、fang'an vs fan'gan 这类合法歧义）
        results: list[tuple[list[str], float]] = []
        seen: set[tuple[str, ...]] = set()
        for score, path in dp[n]:
            if score < best_score - 1.5:
                break
            key = tuple(path)
            if key not in seen:
                seen.add(key)
                results.append((path, score))
                if len(results) >= top_k:
                    break
        return results
