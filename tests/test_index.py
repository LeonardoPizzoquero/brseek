"""Ranking, explanations and saved indexes."""

import json
import math
import zipfile
from pathlib import Path

import pytest

from brseek import Document, Index
from brseek.index import K1, B

HELP = [
    "Prazo para o cancelamento da compra: sete dias após a entrega.",
    "Para trocar a senha, abra as configurações da conta.",
    "O frete é grátis acima de cem reais.",
    "Compras internacionais podem pagar imposto de importação.",
    "Fale com o atendimento por telefone ou mensagem.",
]


def ids(index: Index, query: str, k: int = 10) -> list[str]:
    return [h.document.id for h in index.search(query, k)]


def test_inflections_accents_and_case_match() -> None:
    index = Index.from_texts(HELP)
    assert ids(index, "como CANCELAR minhas compras")[0] == "0"
    assert ids(index, "configuracao de senhas")[0] == "1"
    assert ids(index, "importações")[0] == "3"


def test_pieces_survive_typos_and_compounds() -> None:
    index = Index.from_texts(HELP)
    hit = index.search("atendimeto")[0]
    assert hit.document.id == "4"
    assert (hit.matched, hit.similar) == ((), ("atendimeto",))


def test_hits_say_what_matched() -> None:
    hit = Index.from_texts(HELP).search("cancelar compra urgente")[0]
    assert hit.matched == ("cancelar", "compra")
    assert 0 < hit.score <= 2


def test_nothing_in_common_is_not_a_result() -> None:
    index = Index.from_texts(HELP)
    assert index.search("xyzzy") == []
    assert index.search("") == []
    assert index.search("para o que é") == []  # only function words
    assert Index().search("compra") == []


def test_k_and_ties_keep_the_order_of_the_documents() -> None:
    index = Index.from_texts(["nota fiscal"] * 5)
    assert ids(index, "nota", 3) == ["0", "1", "2"]
    assert ids(index, "nota", 0) == []


def test_titles_are_searched() -> None:
    index = Index([Document("a", "Siga os passos.", "Reembolso"), Document("b", "Outro assunto.")])
    assert ids(index, "reembolsos") == ["a"]


def test_records() -> None:
    index = Index.from_records([{"id": 7, "text": "frete", "title": None}, {"text": "prazo"}])
    assert [d.id for d in index.documents] == ["7", "1"]


def test_scores_are_bm25() -> None:
    """One word that is its own stem and one piece, so both views can be checked by hand."""
    index = Index.from_texts(["sol sol mar", "sol", "mar mar"])
    scores = index._stems.scores(["sol"])

    def bm25(count: int, length: int) -> float:
        idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
        return idf * count * (K1 + 1) / (count + K1 * (1 - B + B * length / 2))

    assert scores[0] / scores[1] == pytest.approx(bm25(2, 3) / bm25(1, 1))
    assert max(scores.values()) == 1.0


def test_adding_after_a_search_updates_the_ranking() -> None:
    index = Index.from_texts(HELP)
    index.search("frete")
    index.add(Document("novo", "Frete, frete e mais frete."))
    assert ids(index, "frete")[0] == "novo"
    assert len(index) == 6


def test_a_saved_index_gives_the_same_results(tmp_path: Path) -> None:
    index = Index([Document(f"d{i}", t, "Ajuda") for i, t in enumerate(HELP)])
    path = tmp_path / "ajuda.brseek"
    index.save(path)
    loaded = Index.load(path)
    for query in ("cancelar compras", "atendimeto", "senha da conta"):
        assert loaded.search(query) == index.search(query)
    loaded.add(Document("novo", "Frete, frete e mais frete."))
    assert ids(loaded, "frete")[0] == "novo"


def test_an_index_from_another_format_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "old.brseek"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("format.json", json.dumps({"brseek": 0}))
    with pytest.raises(ValueError, match="build it again"):
        Index.load(path)


def test_empty_index_can_be_saved(tmp_path: Path) -> None:
    Index().save(tmp_path / "empty.brseek")
    assert len(Index.load(tmp_path / "empty.brseek")) == 0
