"""Baseline: brseek 0.1, BM25 on stems plus BM25 on pieces of words."""

from brseek.index import Document, Index


class Engine:
    def __init__(self, docs: list[tuple[str, str]]) -> None:
        self.index = Index(Document(str(i), text, title) for i, (title, text) in enumerate(docs))

    def search(self, query: str) -> list[int]:
        return [int(hit.document.id) for hit in self.index.search(query, 100)]
