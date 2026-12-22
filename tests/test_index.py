"""Ranking, explanations and saved indexes."""

import json
import zipfile
from pathlib import Path

import pytest

from brseek import Document, Index
from brseek.bm25 import PASSAGE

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
    assert hit.score > 0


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


def test_long_documents_are_judged_by_their_best_passage() -> None:
    filler = " ".join(f"palavra{i}" for i in range(PASSAGE))
    scattered = f"multa {filler} atraso {filler} contrato"
    together = f"{filler} {filler} multa por atraso no contrato"
    index = Index.from_texts([scattered, together, "frete"])
    assert ids(index, "multa por atraso no contrato")[0] == "1"


def test_the_first_long_document_can_come_last() -> None:
    long = " ".join(f"termo{i}" for i in range(2 * PASSAGE))
    one = Index.from_texts([*HELP, long])
    other = Index.from_texts([long, *HELP])
    for query in ("cancelar compras", "termo7 termo8"):
        assert one.search(query)[0].document.text == other.search(query)[0].document.text
        assert one.search(query)[0].score == pytest.approx(other.search(query)[0].score)


def test_words_next_to_each_other_win() -> None:
    index = Index.from_texts(
        ["nota sobre o prazo da entrega e a cobrança fiscal", "cobrança e entrega no prazo da nota fiscal"]
    )
    assert ids(index, "nota fiscal")[0] == "1"


def test_asking_words_do_not_decide() -> None:
    index = Index.from_texts(
        ["Gostaria de saber mais? Queria ajudar, explique.", "Imposto de renda: isenção."]
    )
    assert ids(index, "gostaria de saber se posso ter isenção")[0] == "1"


def test_feedback_reorders_but_adds_nothing() -> None:
    texts = [f"dengue mosquito sintomas {i}" for i in range(8)]
    texts += ["dengue orçamento", "dengue mosquito", *(f"assunto{i} mosquito" for i in range(6))]
    index = Index.from_texts([*texts, *(f"outro tema{i}" for i in range(40))])
    found = ids(index, "dengue", 50)
    assert len(found) == 10  # "assunto mosquito" shares nothing with the query
    assert found.index("9") < found.index("8")


def test_adding_after_a_search_updates_the_ranking() -> None:
    index = Index.from_texts(HELP)
    index.search("frete")
    index.add(Document("novo", "Frete, frete e mais frete."))
    assert ids(index, "frete")[0] == "novo"
    assert len(index) == 6


def test_a_saved_index_gives_the_same_results(tmp_path: Path) -> None:
    long = " ".join(f"termo{i} compra" for i in range(PASSAGE))
    index = Index([Document(f"d{i}", t, "Ajuda") for i, t in enumerate([*HELP, long])])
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
