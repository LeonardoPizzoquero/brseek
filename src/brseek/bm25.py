"""BM25 over whole documents and over their passages."""

from __future__ import annotations

import math
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence

K1 = 1.2
B = 0.75
PASSAGE = 150  # content words in each passage
HEAD = 30  # words of the title repeated in each passage

Scores = dict[int, float]


class View:
    """An inverted index of units of text, documents or passages, for one kind of term."""

    def __init__(self) -> None:
        self.postings: dict[str, tuple[array[int], array[int]]] = {}  # term -> units, counts
        self.lengths = array("I")
        self._norms: list[float] = []

    def add(self, terms: Iterable[str]) -> None:
        unit = len(self.lengths)
        counts = Counter(terms)
        self.lengths.append(counts.total())
        for term, count in counts.items():
            entry = self.postings.get(term)
            if entry is None:
                entry = self.postings[term] = (array("I"), array("I"))
            entry[0].append(unit)
            entry[1].append(count)

    def scores(self, weights: Mapping[str, float]) -> Scores:
        """BM25 of every unit with at least one of the weighted terms."""
        norms = self.norms()
        scores: defaultdict[int, float] = defaultdict(float)
        for term, weight in weights.items():
            entry = self.postings.get(term)
            if entry is None:
                continue
            gain = weight * self.idf(term)
            for unit, count in zip(*entry, strict=True):
                scores[unit] += gain * count / (count + norms[unit])
        return scores

    def frequency(self, term: str) -> int:
        """In how many units the term is."""
        entry = self.postings.get(term)
        return len(entry[0]) if entry else 0

    def idf(self, term: str) -> float:
        having = self.frequency(term)
        return math.log(1 + (len(self.lengths) - having + 0.5) / (having + 0.5))

    def has(self, term: str, unit: int) -> bool:
        entry = self.postings.get(term)
        if entry is None:
            return False
        at = bisect_left(entry[0], unit)  # units are added in order
        return at < len(entry[0]) and entry[0][at] == unit

    def norms(self) -> list[float]:
        """The part of BM25 that depends only on the length of each unit."""
        if len(self._norms) != len(self.lengths):
            average = (sum(self.lengths) / len(self.lengths)) or 1.0
            self._norms = [K1 * (1 - B + B * length / average) for length in self.lengths]
        return self._norms


class Field:
    """One kind of term, indexed by whole documents and by passages of ``PASSAGE`` words.

    Passages start every ``stride`` words and repeat the beginning of the title. They are only
    indexed in collections with long documents: until then a document is its own passage."""

    def __init__(self, to_terms: Callable[[Sequence[str]], Iterable[str]], stride: int) -> None:
        self.whole = View()
        self.passages = View()
        self.owners = array("I")  # passage -> document
        self.starts = array("I")  # passage -> its first word in the document
        self._to_terms = to_terms
        self._stride = stride

    def add(self, words: Sequence[str]) -> None:
        self.whole.add(self._to_terms(words))

    def add_passages(self, document: int, words: Sequence[str], title: int) -> None:
        """``title`` is how many of the words, the first ones, are the title."""
        starts = range(0, max(1, len(words) - PASSAGE // 2), self._stride)
        for start in starts:
            # The last passage takes what is left
            chunk = words[start:] if start == starts[-1] else words[start : start + PASSAGE]
            if start:
                chunk = [*words[: min(title, HEAD)], *chunk]
            self.passages.add(self._to_terms(chunk))
            self.owners.append(document)
            self.starts.append(start)

    @property
    def per_passage(self) -> View:
        """Passages, or the documents themselves if none is long."""
        return self.passages if self.owners else self.whole

    def scores(self, weights: Mapping[str, float]) -> tuple[Scores, dict[int, int]]:
        """Mean of the score of each document and of its best passage, from 0 to 1, and the word
        where that passage starts."""
        whole = scaled(self.whole.scores(weights))
        if not self.owners:
            return whole, {}
        best: Scores = {}
        where: dict[int, int] = {}
        for passage, score in self.passages.scores(weights).items():
            document = self.owners[passage]
            if score > best.get(document, 0.0):
                best[document] = score
                where[document] = self.starts[passage]
        best = scaled(best)
        return {d: (s + best.get(d, 0.0)) / 2 for d, s in whole.items()}, where


def scaled(scores: Scores) -> Scores:
    """Divided by the best one."""
    best = max(scores.values(), default=0.0)
    return {d: s / best for d, s in scores.items()} if best > 0 else {}
