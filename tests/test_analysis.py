"""Stems, pieces and words."""

from pathlib import Path

import pytest

from brseek.analysis import fold, pieces, stem_term, words
from brseek.stemmer import stem

REFERENCE = Path(__file__).with_name("snowball_stems.txt")


def test_stems_match_the_reference_implementation() -> None:
    pairs = [line.split(" ") for line in REFERENCE.read_text(encoding="utf-8").splitlines()]
    assert len(pairs) > 2500
    assert [(w, stem(w)) for w, s in pairs if stem(w) != s] == []


@pytest.mark.parametrize("word", ["", "a", "é", "xz", "aeiou", "123", "ção", "ira", "eira", "são"])
def test_short_and_odd_words_do_not_crash(word: str) -> None:
    assert isinstance(stem(word), str)
    assert pieces(word or "x")


def test_inflections_share_a_term() -> None:
    assert stem_term("cancelamento") == stem_term("cancelar") == stem_term("cancelado")
    assert stem_term("ação") == fold(stem("ação"))


def test_pieces_mark_the_limits_of_the_word() -> None:
    assert pieces("compras") == ("_comp", "compr", "ompra", "mpras", "pras_")
    assert pieces("pé") == ("_pe_",)
    assert pieces("ação")[0] == "_acao"


def test_words_drop_case_and_function_words() -> None:
    assert words("O Prazo PARA a Troca, é de 30 dias!") == ["prazo", "troca", "30", "dias"]
    assert words("") == []
