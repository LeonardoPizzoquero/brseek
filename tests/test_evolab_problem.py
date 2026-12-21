"""The ptbr-retrieval evaluator, on a tiny invented collection."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

PROBLEM = Path(__file__).resolve().parents[1] / "evolab" / "ptbr-retrieval"
DOCS = [["", "cancelamento da compra"], ["Senha", "trocar a senha da conta"], ["", "frete grátis"]]
QUERIES = ["cancelar compras", "senhas", "fretes"]


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"retrieval_{name}", PROBLEM / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("retrieval")
    (root / "dev").mkdir()
    (root / "truth" / "dev").mkdir(parents=True)
    content = {"docs": DOCS, "queries": QUERIES}
    (root / "dev" / "ajuda.json").write_text(json.dumps(content), encoding="utf-8")
    truth = [[[0, 2.0]], [[1, 1.0]], [[2, 1.0]]]
    (root / "truth" / "dev" / "ajuda.json").write_text(json.dumps(truth), encoding="utf-8")
    return root


def run(data_dir: Path, tmp_path: Path, body: str) -> dict[str, object]:
    candidate = tmp_path / "candidate.py"
    candidate.write_text(body, encoding="utf-8")
    result: dict[str, object] = load("evaluator").evaluate(
        str(candidate), str(data_dir), "dev", str(tmp_path)
    )
    return result


def engine(search: str, before: str = "") -> str:
    return (
        f"{before}\nclass Engine:\n    def __init__(self, docs):\n        self.docs = docs\n"
        f"    def search(self, query):\n        {search}\n"
    )


def test_baseline_ranks_the_right_document_first(data_dir: Path, tmp_path: Path) -> None:
    result = run(data_dir, tmp_path, (PROBLEM / "baseline.py").read_text(encoding="utf-8"))
    assert result["valid"], result["feedback"]
    assert result["score"] == 1.0


def test_order_matters_and_feedback_quotes_nothing(data_dir: Path, tmp_path: Path) -> None:
    result = run(data_dir, tmp_path, engine("return [2, 1, 0]"))
    assert result["valid"]
    assert 0.5 < float(str(result["score"])) < 0.8
    missed = run(data_dir, tmp_path, engine("return []"))
    assert missed["score"] == 0.0
    assert "not in the first 100, has half or more" in str(missed["feedback"])
    assert "senha" not in str(missed["feedback"])


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (engine("return []", "import os"), "import of 'os'"),
        (engine("return []", "import brseek.files"), "import of 'brseek.files'"),
        (engine("return open('x')"), "'open'"),
        (engine("return self.docs.load"), "'load'"),
        (engine("return [0, 0]"), "repeated or unknown"),
        (engine("return [99]"), "repeated or unknown"),
        (engine("raise ValueError(query)"), "withheld"),
        ("def search(q):\n    return []\n", "missing top-level class"),
    ],
)
def test_bad_candidates_are_rejected(data_dir: Path, tmp_path: Path, source: str, reason: str) -> None:
    result = run(data_dir, tmp_path, source)
    assert not result["valid"]
    assert reason in str(result["feedback"])


def test_ndcg() -> None:
    ndcg = load("evaluator").ndcg
    assert ndcg([5, 6], {5: 2.0, 6: 1.0}) == 1.0
    assert 0 < ndcg([6, 5], {5: 2.0, 6: 1.0}) < 1
    assert ndcg([7], {5: 1.0}) == 0
