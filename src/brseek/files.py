"""Documents from files: text and Markdown split into passages, CSV and JSON Lines one per row."""

from __future__ import annotations

import csv
import io
import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

from brseek.index import Document

TEXT_SUFFIXES = frozenset({".txt", ".md", ".mdx", ".rst"})
ROW_SUFFIXES = frozenset({".csv", ".jsonl"})
SKIPPED_FOLDERS = frozenset({"node_modules", "__pycache__", "venv"})
PASSAGE_WORDS = 150
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*#*$")
TEXT_FIELDS = ("text", "texto", "content", "conteudo", "body")


def find_files(paths: Iterable[str | Path]) -> list[Path]:
    """The supported files in ``paths``; folders are searched, except hidden and dependency ones."""
    found: list[Path] = []
    for given in map(Path, paths):
        if given.is_file():
            found.append(given)
        elif given.is_dir():
            for path in sorted(given.rglob("*")):
                inside = path.relative_to(given).parts
                hidden = any(p.startswith(".") or p in SKIPPED_FOLDERS for p in inside)
                if path.suffix.lower() in TEXT_SUFFIXES | ROW_SUFFIXES and not hidden and path.is_file():
                    found.append(path)
        else:
            raise FileNotFoundError(f"no such file or folder: {given}")
    return found


def read_text(path: Path) -> str:
    """UTF-8, or the Windows encoding that older Brazilian files use."""
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace")


def passages(text: str, name: str) -> Iterator[Document]:
    """Paragraphs joined up to about 150 words, never across a Markdown heading. The id is
    ``name:line``, and the title is the last heading."""
    title = ""
    start = 0
    size = 0
    block: list[str] = []

    def flush() -> Iterator[Document]:
        nonlocal block, size
        body = "\n".join(block).strip()
        if body:
            yield Document(f"{name}:{start}", body, title)
        block, size = [], 0

    for number, line in enumerate(text.splitlines(), start=1):
        heading = HEADING.match(line)
        if heading or (not line.strip() and size >= PASSAGE_WORDS):
            yield from flush()
        if heading:
            title = heading[1]
            continue
        if not block:
            if not line.strip():
                continue
            start = number
        block.append(line)
        size += len(line.split())
    yield from flush()


def rows(text: str, name: str, suffix: str) -> Iterator[Document]:
    """One document per row. The text is the ``text`` field, or every field when there is none."""
    if suffix == ".jsonl":
        # Not splitlines(): it also breaks at separators that JSON allows inside strings
        records = [json.loads(line) for line in text.split("\n") if line.strip()]
    else:
        first = text.split("\n", 1)[0]
        delimiter = ";" if first.count(";") > first.count(",") else ","
        records = list(csv.DictReader(io.StringIO(text), delimiter=delimiter))
    for number, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"{name}: line {number} is not an object")
        fields = {str(k).strip().lower(): str(v) for k, v in record.items() if k and v not in (None, "")}
        body = next((fields[f] for f in TEXT_FIELDS if f in fields), None)
        title = fields.get("title") or fields.get("titulo") or fields.get("título") or ""
        if body is None:
            body, title = " | ".join(f"{k}: {v}" for k, v in fields.items()), ""
        yield Document(fields.get("id") or f"{name}:{number}", body, title)


def read_documents(paths: Iterable[str | Path]) -> Iterator[Document]:
    for path in find_files(paths):
        suffix = path.suffix.lower()
        text = read_text(path)
        name = path.as_posix()
        yield from rows(text, name, suffix) if suffix in ROW_SUFFIXES else passages(text, name)
