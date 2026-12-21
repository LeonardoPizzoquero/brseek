"""BM25 over two views of the text, stems and pieces of words, added together."""

from __future__ import annotations

import heapq
import json
import math
import zipfile
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from brseek.analysis import pieces, stem_term, words

K1 = 1.2
B = 0.75
FORMAT = 1


@dataclass(frozen=True)
class Document:
    id: str
    text: str
    title: str = ""


@dataclass(frozen=True)
class Hit:
    document: Document
    score: float  # 2.0 is the best document in both views
    matched: tuple[str, ...]  # words of the query found in the document, in any inflection
    similar: tuple[str, ...]  # words of the query that only share pieces with the document


class _View:
    """An inverted index with BM25 scores for one kind of term."""

    def __init__(self) -> None:
        self.postings: dict[str, tuple[array[int], array[int]]] = {}  # term -> documents, counts
        self.lengths = array("I")
        self._norms: list[float] = []

    def add(self, terms: Iterable[str]) -> None:
        document = len(self.lengths)
        counts = Counter(terms)
        self.lengths.append(counts.total())
        for term, count in counts.items():
            entry = self.postings.get(term)
            if entry is None:
                entry = self.postings[term] = (array("I"), array("I"))
            entry[0].append(document)
            entry[1].append(count)

    def scores(self, terms: Iterable[str]) -> dict[int, float]:
        """BM25 of every document with at least one term, divided by the best one."""
        size = len(self.lengths)
        norms = self._length_norms()
        scores: defaultdict[int, float] = defaultdict(float)
        for term, times in Counter(terms).items():
            entry = self.postings.get(term)
            if entry is None:
                continue
            documents, counts = entry
            idf = math.log(1 + (size - len(documents) + 0.5) / (len(documents) + 0.5))
            weight = times * idf * (K1 + 1)
            for document, count in zip(documents, counts, strict=True):
                scores[document] += weight * count / (count + norms[document])
        best = max(scores.values(), default=0.0)
        return {d: s / best for d, s in scores.items()} if best else {}

    def has(self, term: str, document: int) -> bool:
        entry = self.postings.get(term)
        if entry is None:
            return False
        at = bisect_left(entry[0], document)  # documents are added in order
        return at < len(entry[0]) and entry[0][at] == document

    def _length_norms(self) -> list[float]:
        """The part of BM25 that depends only on the length of each document."""
        if len(self._norms) != len(self.lengths):
            average = (sum(self.lengths) / len(self.lengths)) or 1.0
            self._norms = [K1 * (1 - B + B * length / average) for length in self.lengths]
        return self._norms


class Index:
    """A searchable collection of Portuguese documents, in memory.

    >>> index = Index.from_texts(["Prazo para o cancelamento da compra", "Troca de senha"])
    >>> index.search("como cancelar minhas compras")[0].document.id
    '0'
    """

    def __init__(self, documents: Iterable[Document] = ()) -> None:
        self.documents: list[Document] = []
        self._stems = _View()
        self._pieces = _View()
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
        found = words(f"{document.title} {document.text}")
        self.documents.append(document)
        self._stems.add(stem_term(w) for w in found)
        self._pieces.add(p for w in found for p in pieces(w))

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """The ``k`` best documents, best first. Documents with nothing in common are left out."""
        wanted = words(query)
        by_stem = self._stems.scores(stem_term(w) for w in wanted)
        by_piece = self._pieces.scores(p for w in wanted for p in pieces(w))
        total = {d: by_stem.get(d, 0.0) + s for d, s in by_piece.items()}
        best = heapq.nsmallest(k, total.items(), key=lambda item: (-item[1], item[0]))
        return [self._hit(d, score, wanted) for d, score in best]

    def _hit(self, document: int, score: float, wanted: Sequence[str]) -> Hit:
        matched, similar = [], []
        for word in dict.fromkeys(wanted):
            if self._stems.has(stem_term(word), document):
                matched.append(word)
            elif any(self._pieces.has(p, document) for p in pieces(word)):
                similar.append(word)
        return Hit(self.documents[document], score, tuple(matched), tuple(similar))

    def save(self, path: str | Path) -> None:
        """Write the index to one file, so that it does not have to be built again."""
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            archive.writestr("format.json", json.dumps({"brseek": FORMAT, "documents": len(self)}))
            rows = ([d.id, d.title, d.text] for d in self.documents)
            archive.writestr("documents.json", json.dumps(list(rows), ensure_ascii=False))
            for name, view in (("stems", self._stems), ("pieces", self._pieces)):
                terms = list(view.postings)
                sizes = [len(view.postings[t][0]) for t in terms]
                archive.writestr(f"{name}.json", json.dumps([terms, sizes], ensure_ascii=False))
                archive.writestr(f"{name}.lengths", _to_bytes([view.lengths]))
                archive.writestr(f"{name}.documents", _to_bytes([view.postings[t][0] for t in terms]))
                archive.writestr(f"{name}.counts", _to_bytes([view.postings[t][1] for t in terms]))

    @classmethod
    def load(cls, path: str | Path) -> Index:
        index = cls()
        with zipfile.ZipFile(path) as archive:
            found = json.loads(archive.read("format.json")).get("brseek")
            if found != FORMAT:
                raise ValueError(f"{path}: index format {found}, expected {FORMAT}; build it again")
            index.documents = [
                Document(i, text, title) for i, title, text in _read(archive, "documents.json")
            ]
            for name, view in (("stems", index._stems), ("pieces", index._pieces)):
                terms, sizes = _read(archive, f"{name}.json")
                view.lengths = _from_bytes(archive.read(f"{name}.lengths"))
                documents = _from_bytes(archive.read(f"{name}.documents"))
                counts = _from_bytes(archive.read(f"{name}.counts"))
                start = 0
                for term, size in zip(terms, sizes, strict=True):
                    view.postings[term] = (documents[start : start + size], counts[start : start + size])
                    start += size
        return index


def _read(archive: zipfile.ZipFile, name: str) -> Any:
    return json.loads(archive.read(name))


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
