"""Baseline: brseek 0.1, BM25 on stems plus BM25 on pieces of words, each divided by its best score."""

import heapq
import math
from collections import Counter, defaultdict

from brseek.analysis import pieces, stem_term, words

K1 = 1.2
B = 0.75


class BM25:
    def __init__(self, texts: list[list[str]]) -> None:
        self.postings: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)
        for document, terms in enumerate(texts):
            for term, count in Counter(terms).items():
                self.postings[term].append((document, count))
        average = sum(map(len, texts)) / max(1, len(texts)) or 1.0
        self.norms = [K1 * (1 - B + B * len(terms) / average) for terms in texts]

    def scores(self, terms: list[str]) -> dict[int, float]:
        scores: defaultdict[int, float] = defaultdict(float)
        for term, times in Counter(terms).items():
            having = self.postings.get(term, [])
            idf = math.log(1 + (len(self.norms) - len(having) + 0.5) / (len(having) + 0.5))
            for document, count in having:
                scores[document] += times * idf * count / (count + self.norms[document])
        best = max(scores.values(), default=1.0)
        return {d: s / best for d, s in scores.items()}


class Engine:
    def __init__(self, docs: list[tuple[str, str]]) -> None:
        texts = [words(f"{title} {text}") for title, text in docs]
        self.stems = BM25([[stem_term(w) for w in text] for text in texts])
        self.pieces = BM25([[p for w in text for p in pieces(w)] for text in texts])

    def search(self, query: str) -> list[int]:
        wanted = words(query)
        by_stem = self.stems.scores([stem_term(w) for w in wanted])
        by_piece = self.pieces.scores([p for w in wanted for p in pieces(w)])
        total = {d: by_stem.get(d, 0.0) + s for d, s in by_piece.items()}
        return heapq.nsmallest(100, total, key=lambda d: (-total[d], d))
