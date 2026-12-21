"""Command line: index files, then search them."""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from brseek import __version__
from brseek.files import read_documents
from brseek.index import Hit, Index

INDEX_SUFFIX = ".brseek"


def open_index(paths: Sequence[str]) -> Index:
    """A saved index, or one built now from files and folders."""
    if len(paths) == 1 and paths[0].endswith(INDEX_SUFFIX):
        return Index.load(paths[0])
    return Index(read_documents(paths))


def hit_data(hit: Hit) -> dict[str, Any]:
    return {
        "id": hit.document.id,
        "title": hit.document.title,
        "text": hit.document.text,
        "score": round(hit.score, 4),
        "matched": list(hit.matched),
        "similar": list(hit.similar),
    }


def render(hit: Hit, position: int, width: int) -> str:
    document = hit.document
    head = f"{position}. {document.id}" + (f"  {document.title}" if document.title else "")
    why = f"matched: {', '.join(hit.matched) or '-'}"
    why += f"; similar: {', '.join(hit.similar)}" if hit.similar else ""
    body = textwrap.shorten(document.text, width, placeholder=" ...")
    return f"{head}\n   score {hit.score:.2f}; {why}\n{textwrap.indent(textwrap.fill(body, 96), '   ')}"


def cmd_index(args: argparse.Namespace) -> int:
    index = Index(read_documents(args.paths))
    output = Path(args.output)
    if output.suffix != INDEX_SUFFIX:
        raise ValueError(f"the index file must end in {INDEX_SUFFIX}")
    index.save(output)
    print(f"{len(index)} documents indexed in {output}")
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    hits = open_index(args.paths).search(args.query, args.k)
    if args.json:
        print(json.dumps([hit_data(h) for h in hits], ensure_ascii=False, indent=2))
    elif hits:
        print("\n\n".join(render(h, i, args.width) for i, h in enumerate(hits, start=1)))
    else:
        print("nothing found", file=sys.stderr)
    return 0 if hits else 1


def cmd_mcp(args: argparse.Namespace) -> int:
    from brseek.mcp_server import run  # noqa: PLC0415 - mcp is an optional dependency

    run()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="brseek", description="BM25 search for Brazilian Portuguese")
    parser.add_argument("--version", action="version", version=f"brseek {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("search", help="search files, folders or a saved index")
    p.add_argument("query")
    p.add_argument("paths", nargs="+", help=f".txt, .md, .csv, .jsonl, folders, or one {INDEX_SUFFIX} file")
    p.add_argument("-k", type=int, default=5, help="how many results (default: 5)")
    p.add_argument("--width", type=int, default=300, help="characters of text to show")
    p.add_argument("--json", action="store_true", help="machine-readable output, with the whole text")
    p.set_defaults(handler=cmd_search)
    p = commands.add_parser("index", help="save an index, to search it again without reading the files")
    p.add_argument("paths", nargs="+")
    p.add_argument("-o", "--output", default=f"index{INDEX_SUFFIX}")
    p.set_defaults(handler=cmd_index)
    p = commands.add_parser("mcp", help="run the MCP server over stdio")
    p.set_defaults(handler=cmd_mcp)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(errors="backslashreplace")  # never crash on what a console cannot show
    args = build_parser().parse_args(argv)
    try:
        code: int = args.handler(args)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return code


if __name__ == "__main__":
    raise SystemExit(main())
