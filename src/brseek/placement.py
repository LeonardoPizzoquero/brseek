"""Where the words of a query are in a document: early, in one short span, close to each other."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Mapping, Sequence

EARLY_WEIGHT = 0.25
SPAN_WEIGHT = 0.3
NEAR_WEIGHT = 0.5
LEAD = 20  # a word that first appears here is worth half of one that opens the document
HALF_SPAN = 20  # a span, about two sentences, has twice this many content words
WINDOW = 8  # content words between two query words that still count as close
BACKWARD = 0.6  # two words in the opposite order of the query are worth less

Places = Mapping[str, Sequence[int]]


class Placement:
    """Scores documents for one query, given how rare each of its words is."""

    def __init__(self, terms: Sequence[str], idf: Mapping[str, float]) -> None:
        self._idf = idf
        self._known = sum(idf.values())
        self._pairs: dict[tuple[str, str], float] = {}  # words next to each other, or almost
        for gap, strength in ((1, 1.0), (2, 0.5)):
            for a, b in zip(terms, terms[gap:], strict=False):
                if a != b and a in idf and b in idf:
                    weight = strength * min(idf[a], idf[b])
                    self._pairs[a, b] = max(self._pairs.get((a, b), 0.0), weight)

    def score(self, places: Places, title: int, norm: float) -> float:
        """``places`` has the positions of each query word found in the document, ``title`` the number
        of words in its title and ``norm`` its BM25 length norm."""
        if not places:
            return 0.0
        idf = self._idf
        early = sum(idf[t] * LEAD / (LEAD + max(0, at[0] - title)) for t, at in places.items())
        score = (EARLY_WEIGHT * early + SPAN_WEIGHT * self._best_span(places, title)) / self._known
        if self._pairs and len(places) > 1:
            near = 0.0
            for (a, b), weight in self._pairs.items():
                if a in places and b in places:
                    amount = closeness(places[a], places[b])
                    near += weight * amount / (amount + norm)
            score += NEAR_WEIGHT * near / sum(self._pairs.values())
        return score

    def _best_span(self, places: Places, title: int) -> float:
        """Weight of the query words in the span that has most of them. Words of the title count
        for every span."""
        everywhere = 0.0
        spans: defaultdict[int, float] = defaultdict(float)
        for term, at in places.items():
            if at[0] < title:
                everywhere += self._idf[term]
                continue
            blocks = {place // HALF_SPAN for place in at}
            # A span is a block and the next one, so a word is in the span of its block and the previous
            for span in blocks | {block - 1 for block in blocks}:
                spans[span] += self._idf[term]
        return everywhere + max(spans.values(), default=0.0)


def closeness(first: Sequence[int], second: Sequence[int]) -> float:
    """Sum of 1/distance over the close occurrences of two words."""
    after, before = 1.0, BACKWARD
    if len(first) > len(second):
        first, second = second, first
        after, before = before, after
    total = 0.0
    for position in first:
        at = bisect_left(second, position)
        best = 0.0
        if at < len(second) and second[at] - position <= WINDOW:
            best = after / (second[at] - position)
        if at > 0 and position - second[at - 1] <= WINDOW:
            best = max(best, before / (position - second[at - 1]))
        total += best
    return total
