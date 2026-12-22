"""The parts of the ranking, checked by hand."""

import math

import pytest

from brseek.bm25 import K1, PASSAGE, B, Field, View, scaled
from brseek.placement import BACKWARD, Placement, closeness
from brseek.query import ASKING_WEIGHT, NAME_WEIGHT, names, weigh


def test_scores_are_bm25() -> None:
    view = View()
    for text in ("sol sol mar", "sol", "mar mar"):
        view.add(text.split())

    def bm25(count: int, length: int) -> float:
        idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
        return idf * count / (count + K1 * (1 - B + B * length / 2))

    assert view.scores({"sol": 2.0, "lua": 1.0}) == pytest.approx({0: 2 * bm25(2, 3), 1: 2 * bm25(1, 1)})
    assert (view.frequency("sol"), view.frequency("lua")) == (2, 0)
    assert view.has("sol", 1)
    assert not view.has("sol", 2)
    assert not view.has("lua", 0)


def test_scaled() -> None:
    assert scaled({1: 4.0, 2: 1.0}) == {1: 1.0, 2: 0.25}
    assert scaled({}) == {}


def test_passages_cover_the_document_and_repeat_the_title() -> None:
    field = Field(list, stride=PASSAGE // 2)
    text = ["titulo", *(f"p{i}" for i in range(2 * PASSAGE))]
    field.add(text)
    field.add_passages(0, text, title=1)
    assert list(field.starts) == [0, 75, 150, 225]
    assert field.per_passage.frequency("titulo") == 4
    assert all(field.passages.frequency(word) for word in text)
    scores, where = field.scores({f"p{2 * PASSAGE - 1}": 1.0})
    assert scores == {0: 1.0}
    assert where == {0: 225}


def test_names_and_asking_words() -> None:
    assert weigh("Como posso pagar o IPTU em Santos?") == [
        ("posso", ASKING_WEIGHT),
        ("pagar", 1.0),
        ("iptu", NAME_WEIGHT),
        ("santos", NAME_WEIGHT),
    ]
    assert names("Pagar. Santos fica longe") == set()  # it starts a sentence
    assert names("COMO PAGAR IPTU") == set()  # capitals everywhere


def test_closeness_prefers_the_order_of_the_query() -> None:
    assert closeness([3], [4]) == 1.0
    assert closeness([4], [3]) == BACKWARD
    assert closeness([0, 20], [2]) == 0.5
    assert closeness([4, 30, 60], [3]) == BACKWARD
    assert closeness([0], [50]) == 0.0


def test_placement_prefers_early_and_together() -> None:
    placement = Placement(["nota", "fiscal"], {"nota": 1.0, "fiscal": 2.0})
    together = placement.score({"nota": [100], "fiscal": [101]}, 0, 1.0)
    apart = placement.score({"nota": [100], "fiscal": [300]}, 0, 1.0)
    early = placement.score({"nota": [0], "fiscal": [1]}, 0, 1.0)
    in_title = placement.score({"nota": [0], "fiscal": [300]}, 1, 1.0)
    assert early > together > apart > 0
    assert in_title > apart
    assert placement.score({}, 0, 1.0) == 0.0
