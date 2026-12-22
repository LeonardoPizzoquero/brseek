"""A searchable collection: BM25 on stems and on pieces of words, where the words are, and feedback."""

from __future__ import annotations

import heapq
import json
import zipfile
from array import array
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from brseek.analysis import pieces, stem_term, words
from brseek.bm25 import PASSAGE, Field, Scores, View
from brseek.placement import Placement
from brseek.query import ASKING_WEIGHT, weigh

PIECES_WEIGHT = 0.9
CANDIDATES = 150  # documents where the places of the words are compared

FEEDBACK_WEIGHT = 0.25
FEEDBACK_DOCUMENTS = 8  # the first ones, that suggest other words
FEEDBACK_TERMS = 30
COMMON = 0.2  # words in more than this part of the collection are not suggested
FEW = 20  # smaller collections say too little about which words go together

FORMAT = 1


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    title: str = ""


@dataclass(frozen=True)
class Hit:
    document: Document
    score: float  # only comparable with the other results of the same search
    matched: tuple[str, ...]  # words of the query found in the document, in any inflection
    similar: tuple[str, ...]  # words of the query that only share pieces with the document


def _stems(found: Sequence[str]) -> list[str]:
    return [stem_term(w) for w in found]


def _pieces(found: Sequence[str]) -> list[str]:
    return [p for w in found for p in pieces(w)]


class Index:
    """A searchable collection of Portuguese documents, in memory.

    >>> index = Index.from_texts(["Prazo para o cancelamento da compra", "Troca de senha"])
    >>> index.search("como cancelar minhas compras")[0].document.id
    '0'
    """

    def __init__(self, documents: Iterable[Document] = ()) -> None:
        self.documents: list[Document] = []
        self._stems = Field(_stems, PASSAGE // 2)
        self._pieces = Field(_pieces, PASSAGE)  # they take more room, so passages do not overlap
        self._numbers: dict[str, int] = {}  # stem -> its number, in the order of the postings
        self._names: list[str] = []
        self._tokens: list[array[int]] = []  # the stems of each document, in order
        self._sorted: dict[int, tuple[array[int], array[int]]] = {}  # see _positions
        self._titles = array("I")  # content words in each title
        for document in documents:
            self.add(document)

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> Index:
        """Index plain texts; the id of each one is its position."""
        return cls(Document(str(i), text) for i, text in enumerate(texts))

    @classmethod
    def from_records(cls, records: Iterable[Mapping[str, Any]]) -> Index:
        """Index dictionaries with ``text`` and optionally ``id`` and ``title``."""
        return cls(
            Document(str(r.get("id", i)), str(r["text"]), str(r.get("title") or ""))
            for i, r in enumerate(records)
        )

    def __len__(self) -> int:
        return len(self.documents)

    def add(self, document: Document) -> None:
        title, text = words(document.title), words(document.text)
        found = title + text
        number = len(self.documents)
        if len(found) > PASSAGE and not self._stems.owners:  # the first long document
            for earlier, other in enumerate(self.documents):
                self._add_passages(earlier, words(other.title) + words(other.text), self._titles[earlier])
        self.documents.append(document)
        self._titles.append(len(title))
        self._stems.add(found)
        self._pieces.add(found)
        if self._stems.owners or len(found) > PASSAGE:
            self._add_passages(number, found, len(title))
        tokens = array("I")
        for stem in _stems(found):
            if stem not in self._numbers:
                self._numbers[stem] = len(self._names)
                self._names.append(stem)
            tokens.append(self._numbers[stem])
        self._tokens.append(tokens)

    def _add_passages(self, number: int, found: list[str], title: int) -> None:
        self._stems.add_passages(number, found, title)
        self._pieces.add_passages(number, found, title)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """The ``k`` best documents, best first. Documents with nothing in common are left out."""
        wanted = weigh(query)
        by_stem: defaultdict[str, float] = defaultdict(float)
        by_piece: defaultdict[str, float] = defaultdict(float)
        for word, weight in wanted:
            by_stem[stem_term(word)] += weight
            for piece in pieces(word):
                by_piece[piece] += weight
        total: defaultdict[int, float] = defaultdict(float)
        scores, passages = self._stems.scores(by_stem)
        for document, score in scores.items():
            total[document] += score
        for document, score in self._pieces.scores(by_piece)[0].items():
            total[document] += PIECES_WEIGHT * score
        if not total:
            return []
        self._add_placement([stem_term(w) for w, weight in wanted if weight > ASKING_WEIGHT], total)
        self._add_feedback(by_stem, passages, total)
        return [self._hit(d, total[d], [w for w, _ in wanted]) for d in _first(total, k)]

    def _add_placement(self, terms: list[str], total: Scores) -> None:
        # Almost every long document has the common words, so passages tell better which are rare
        rare = self._stems.per_passage
        idf = {t: rare.idf(t) for t in dict.fromkeys(terms) if t in self._numbers}
        if not idf:
            return
        placement = Placement(terms, idf)
        whole = self._stems.whole
        norms = whole.norms()
        for document in _first(total, CANDIDATES):
            places = {t: self._positions(t, document) for t in idf if whole.has(t, document)}
            total[document] += placement.score(places, self._titles[document], norms[document])

    def _positions(self, term: str, document: int) -> array[int]:
        """Where the term is in the document. The words of each document are sorted by stem the first
        time that they are needed."""
        known = self._sorted.get(document)
        if known is None:
            tokens = self._tokens[document]
            order = array("I", sorted(range(len(tokens)), key=tokens.__getitem__))
            known = self._sorted[document] = (array("I", [tokens[i] for i in order]), order)
        numbers, order = known
        number = self._numbers[term]
        return order[bisect_left(numbers, number) : bisect_right(numbers, number)]

    def _add_feedback(self, asked: Mapping[str, float], passages: dict[int, int], total: Scores) -> None:
        """The words that the first documents share bring related documents up a little."""
        size = len(self.documents)
        if size < FEW:
            return
        first = _first(total, FEEDBACK_DOCUMENTS)
        suggested: defaultdict[int, float] = defaultdict(float)
        support: Counter[int] = Counter()
        for document in first:
            start = passages.get(document, 0)
            chunk = self._tokens[document][start : start + PASSAGE]
            trust = (total[document] / total[first[0]]) ** 2 / max(1, len(chunk))
            for number, count in Counter(chunk).items():
                suggested[number] += trust * count
                support[number] += 1
        view = self._stems.whole
        weights = {}
        for number, weight in suggested.items():
            term = self._names[number]
            shared = support[number] > 1 and view.frequency(term) <= max(2, size * COMMON)
            if shared and len(term) > 2 and term not in asked:
                weights[term] = weight * view.idf(term)
        best = heapq.nlargest(FEEDBACK_TERMS, weights, key=lambda t: (weights[t], t))
        for document, score in self._stems.scores({t: weights[t] for t in best})[0].items():
            if document in total:
                total[document] += FEEDBACK_WEIGHT * score

    def _hit(self, document: int, score: float, wanted: Sequence[str]) -> Hit:
        matched, similar = [], []
        for word in dict.fromkeys(wanted):
            if self._stems.whole.has(stem_term(word), document):
                matched.append(word)
            elif any(self._pieces.whole.has(p, document) for p in pieces(word)):
                similar.append(word)
        return Hit(self.documents[document], score, tuple(matched), tuple(similar))

    def _views(self) -> dict[str, View]:
        return {
            "stems": self._stems.whole,
            "stem-passages": self._stems.passages,
            "pieces": self._pieces.whole,
            "piece-passages": self._pieces.passages,
        }

    def save(self, path: str | Path) -> None:
        """Write the index to one file, so that it does not have to be built again."""
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            archive.writestr("format.json", json.dumps({"brseek": FORMAT, "documents": len(self)}))
            rows = ([d.id, d.title, d.text] for d in self.documents)
            archive.writestr("documents.json", json.dumps(list(rows), ensure_ascii=False))
            archive.writestr("titles", _to_bytes([self._titles]))
            archive.writestr("tokens", _to_bytes(self._tokens))
            for name, field in (("stems", self._stems), ("pieces", self._pieces)):
                archive.writestr(f"{name}.owners", _to_bytes([field.owners]))
                archive.writestr(f"{name}.starts", _to_bytes([field.starts]))
            for name, view in self._views().items():
                terms = list(view.postings)
                sizes = [len(view.postings[t][0]) for t in terms]
                archive.writestr(f"{name}.json", json.dumps([terms, sizes], ensure_ascii=False))
                archive.writestr(f"{name}.lengths", _to_bytes([view.lengths]))
                archive.writestr(f"{name}.units", _to_bytes([view.postings[t][0] for t in terms]))
                archive.writestr(f"{name}.counts", _to_bytes([view.postings[t][1] for t in terms]))

    @classmethod
    def load(cls, path: str | Path) -> Index:
        index = cls()
        with zipfile.ZipFile(path) as archive:
            found = json.loads(archive.read("format.json")).get("brseek")
            if found != FORMAT:
                raise ValueError(f"{path}: index format {found}, expected {FORMAT}; build it again")
            index.documents = [
                Document(i, text, title) for i, title, text in json.loads(archive.read("documents.json"))
            ]
            for name, view in index._views().items():
                terms, sizes = json.loads(archive.read(f"{name}.json"))
                view.lengths = _from_bytes(archive.read(f"{name}.lengths"))
                units = _split(_from_bytes(archive.read(f"{name}.units")), sizes)
                counts = _split(_from_bytes(archive.read(f"{name}.counts")), sizes)
                view.postings = dict(zip(terms, zip(units, counts, strict=True), strict=True))
            for name, field in (("stems", index._stems), ("pieces", index._pieces)):
                field.owners = _from_bytes(archive.read(f"{name}.owners"))
                field.starts = _from_bytes(archive.read(f"{name}.starts"))
            index._titles = _from_bytes(archive.read("titles"))
            index._tokens = _split(_from_bytes(archive.read("tokens")), index._stems.whole.lengths)
            index._names = list(index._stems.whole.postings)
            index._numbers = {name: number for number, name in enumerate(index._names)}
        return index


def _first(scores: Scores, k: int) -> list[int]:
    """The ``k`` best documents; ties keep the order of the collection."""
    return heapq.nsmallest(k, scores, key=lambda d: (-scores[d], d))


def _split(numbers: array[int], sizes: Iterable[int]) -> list[array[int]]:
    parts = []
    start = 0
    for size in sizes:
        parts.append(numbers[start : start + size])
        start += size
    return parts


def _swap_if_needed(numbers: array[int]) -> array[int]:
    """Files are little-endian, whatever the machine."""
    if array("H", b"\x01\x00")[0] != 1:
        numbers.byteswap()
    return numbers


def _to_bytes(parts: Iterable[array[int]]) -> bytes:
    joined = array("I")
    for part in parts:
        joined.extend(part)
    return _swap_if_needed(joined).tobytes()


def _from_bytes(data: bytes) -> array[int]:
    numbers = array("I")
    numbers.frombytes(data)
    return _swap_if_needed(numbers)
