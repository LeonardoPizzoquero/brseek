"""MCP server: lets an AI agent search Portuguese documents by words, without a model or a GPU."""

from __future__ import annotations

from typing import Any

from mcp.server import MCPServer

from brseek.cli import hit_data, open_index
from brseek.index import Index

MAX_RESULTS = 50

mcp = MCPServer("brseek")


def _results(index: Index, query: str, k: int) -> dict[str, Any]:
    hits = index.search(query, max(1, min(k, MAX_RESULTS)))
    return {"documents_searched": len(index), "results": [hit_data(h) for h in hits]}


@mcp.tool(structured_output=True)
def search_files(query: str, paths: list[str], k: int = 5) -> dict[str, Any]:
    """Search Portuguese text in files or folders (.txt, .md, .csv, .jsonl, or one saved .brseek
    index) and return the best passages.

    Write the query in plain Portuguese: inflections and accents are handled ("cancelar compras"
    finds "cancelamento da compra"), but synonyms are not, so try other words if nothing fits.
    Each result has an id (file:line), the text, a score to compare them, the query words it matched
    and the ones that are only similar."""
    return _results(open_index(paths), query, k)


@mcp.tool(structured_output=True)
def search_texts(query: str, texts: list[str], k: int = 5) -> dict[str, Any]:
    """Rank a list of Portuguese texts for a query, best first. The id of each result is its
    position in the list. Useful to rerank or filter what another search returned."""
    return _results(Index.from_texts(texts), query, k)


def run() -> None:
    mcp.run()


if __name__ == "__main__":
    run()
