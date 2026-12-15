"""BM25：中文按「字符 bigram + 单字」分词，英文/数字按词切。

为什么要 BM25 而不是只用向量：校园问答里高频出现「IT101」「010-6449-2130」
「23:00」这类强专有名词，哈希/BGE 向量对精确串的召回都不稳，BM25 的
精确匹配正好补位。混合后由 RRF 融合，避免两路分数量纲不可比的问题。
"""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+(?:[.\-/][a-z0-9]+)*|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    text = text.lower()
    chars = [c for c in text if "\u4e00" <= c <= "\u9fff"]
    latin = [t for t in TOKEN.findall(text) if not ("\u4e00" <= t[0] <= "\u9fff")]
    bigrams = [a + b for a, b in zip(chars, chars[1:])]
    return chars + bigrams + latin


class BM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(d) for d in docs]
        self.doc_len = [len(t) for t in self.tokens]
        self.avg_len = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        df: Counter[str] = Counter()
        for toks in self.tokens:
            df.update(set(toks))
        n = len(self.tokens)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = [Counter(t) for t in self.tokens]

    def search(self, query: str, top_k: int = 6) -> list[tuple[int, float]]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.tokens:
            return []
        scores: list[float] = []
        for i, tf in enumerate(self.tf):
            score = 0.0
            dl = self.doc_len[i] or 1
            for token in q_tokens:
                if token not in tf:
                    continue
                freq = tf[token]
                denom = freq + self.k1 * (1 - self.b + self.b * dl / (self.avg_len or 1))
                score += self.idf.get(token, 0.0) * freq * (self.k1 + 1) / denom
            scores.append(score)
        ranked = sorted(range(len(scores)), key=lambda i: -scores[i])[:top_k]
        return [(i, scores[i]) for i in ranked if scores[i] > 0]
