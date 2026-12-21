"""Files, command line and MCP server."""

import asyncio
import json
from pathlib import Path

import pytest

from brseek.cli import main
from brseek.files import find_files, passages, read_documents

GUIDE = """Introdução ao guia.

# Compras

Para cancelar a compra, abra o pedido.

## Trocas

A troca é grátis em até sete dias.
"""


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "guia.md").write_text(GUIDE, encoding="utf-8")
    (tmp_path / "antigo.txt").write_bytes("Promoção de verão".encode("cp1252"))
    (tmp_path / "perguntas.csv").write_text(
        "id;titulo;texto\np1;Frete;Entrega em três dias\n", encoding="utf-8-sig"
    )
    (tmp_path / "pessoas.csv").write_text("cidade,estado\nRecife,PE\n", encoding="utf-8")
    (tmp_path / "linhas.jsonl").write_text('{"text": "Nota fiscal eletrônica"}\n\n', encoding="utf-8")
    (tmp_path / "foto.png").write_bytes(b"\x89PNG")
    for hidden in (".git", "node_modules"):
        (tmp_path / hidden).mkdir()
        (tmp_path / hidden / "x.md").write_text("compra", encoding="utf-8")
    return tmp_path


def test_folders_skip_hidden_and_unsupported_files(folder: Path) -> None:
    names = {p.name for p in find_files([folder])}
    assert names == {"guia.md", "antigo.txt", "perguntas.csv", "pessoas.csv", "linhas.jsonl"}
    with pytest.raises(FileNotFoundError):
        find_files([folder / "nada"])


def test_passages_follow_headings_and_know_their_line() -> None:
    found = list(passages(GUIDE, "guia.md"))
    assert [(d.id, d.title) for d in found] == [
        ("guia.md:1", ""),
        ("guia.md:5", "Compras"),
        ("guia.md:9", "Trocas"),
    ]


def test_long_text_is_split_between_paragraphs() -> None:
    paragraph = "palavra " * 100
    found = list(passages("\n\n".join([paragraph] * 5), "a.txt"))
    assert [len(d.text.split()) for d in found] == [200, 200, 100]


def test_rows_and_encodings(folder: Path) -> None:
    documents = {d.id.rsplit("/", 1)[-1]: d for d in read_documents([folder])}
    assert documents["p1"].title == "Frete"
    assert documents["pessoas.csv:1"].text == "cidade: Recife | estado: PE"
    assert documents["linhas.jsonl:1"].text == "Nota fiscal eletrônica"
    assert documents["antigo.txt:1"].text == "Promoção de verão"


def test_json_lines_may_hold_unicode_separators(tmp_path: Path) -> None:
    text = "linha\u2028separada"
    (tmp_path / "x.jsonl").write_text(json.dumps({"text": text}, ensure_ascii=False) + "\n", encoding="utf-8")
    assert [d.text for d in read_documents([tmp_path])] == [text]


def test_a_bad_line_says_where(tmp_path: Path) -> None:
    (tmp_path / "x.jsonl").write_text("[1]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        list(read_documents([tmp_path]))


def test_search_files_and_saved_index(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["search", "cancelamento de compras", str(folder), "--json"]) == 0
    direct = json.loads(capsys.readouterr().out)
    assert direct[0]["id"].endswith("guia.md:5")
    assert direct[0]["matched"] == ["cancelamento", "compras"]
    saved = folder / "docs.brseek"
    assert main(["index", str(folder), "-o", str(saved)]) == 0
    capsys.readouterr()
    assert main(["search", "cancelamento de compras", str(saved), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == direct
    assert main(["search", "cancelamento", str(saved)]) == 0
    assert "matched: cancelamento" in capsys.readouterr().out


def test_cli_errors(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["search", "xyzzy", str(folder)]) == 1
    assert main(["search", "x", str(folder / "nada")]) == 2
    assert main(["index", str(folder), "-o", "indice.zip"]) == 2
    assert "must end in .brseek" in capsys.readouterr().err


def test_mcp_tools(folder: Path) -> None:
    pytest.importorskip("mcp")
    from mcp import Client

    from brseek.mcp_server import mcp

    async def call() -> tuple[object, object]:
        async with Client(mcp) as client:
            files = await client.call_tool("search_files", {"query": "trocar", "paths": [str(folder)]})
            texts = await client.call_tool("search_texts", {"query": "senhas", "texts": ["frete", "a senha"]})
            return files.structured_content, texts.structured_content

    files, texts = asyncio.run(call())
    assert files["results"][0]["title"] == "Trocas"  # type: ignore[index]
    assert [r["id"] for r in texts["results"]] == ["1"]  # type: ignore[index]
