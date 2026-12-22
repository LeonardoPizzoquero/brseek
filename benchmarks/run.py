"""Compare brseek with plain BM25 on Brazilian Portuguese collections with judged answers.

    pip install pyarrow
    python benchmarks/run.py                 # the development collections
    python benchmarks/run.py --final         # Quati and the other half of JurisTCU, where 0.1 failed

The collections come from MTEB-BR (https://huggingface.co/MTEB-BR) and are downloaded to .data/,
never committed. The references use the BM25 code and parameters of brseek, with other terms.

All of them were used to choose the method of brseek 0.2: benchmarks/confirm.py has the collections
that were not. The README tells when each one was measured. JurisTCU is split in two by query, with
the CRC-32 of the query id.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import random
import sys
import time
import urllib.request
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from zlib import crc32

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brseek import Document, Index
from brseek.analysis import WORD, stem_term, words
from brseek.bm25 import View

DATA = Path(__file__).resolve().parents[1] / ".data"
API = "https://huggingface.co/api/datasets/MTEB-BR/{name}/parquet"
DEV = ("FaQuADIR", "FaqBacenRetrieval", "MedPTRetrieval", "BRTaxQAR", "JurisTCU")
FINAL = ("Quati", "JurisTCU-final")
Ranker = Callable[[str], list[int]]


def bm25(texts: Sequence[str], terms: Callable[[str], list[str]]) -> Ranker:
    view = View()
    for text in texts:
        view.add(terms(text))

    def rank(query: str) -> list[int]:
        scores = view.scores(Counter(terms(query)))
        return heapq.nsmallest(100, scores, key=lambda d: (-scores[d], d))

    return rank


def brseek(texts: Sequence[str]) -> Ranker:
    index = Index(Document(str(i), text) for i, text in enumerate(texts))
    return lambda query: [int(hit.document.id) for hit in index.search(query, 100)]


SYSTEMS: dict[str, Callable[[Sequence[str]], Ranker]] = {
    "BM25, plain words": lambda texts: bm25(texts, lambda t: WORD.findall(t.lower())),
    "BM25, Snowball stems": lambda texts: bm25(texts, lambda t: [stem_term(w) for w in words(t)]),
    "brseek": brseek,
}
Judged = dict[str, dict[str, float]]


def table(name: str, part: str) -> list[dict[str, object]]:
    import pyarrow.parquet as pq

    folder = DATA / name
    files = sorted(folder.glob(f"{part}-*.parquet"))
    if not files:
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(API.format(name=name)) as response:
            urls = next(iter(json.load(response)[part].values()))
        for i, url in enumerate(urls):
            urllib.request.urlretrieve(url, folder / f"{part}-{i}.parquet")
        files = sorted(folder.glob(f"{part}-*.parquet"))
    return [row for f in files for row in pq.read_table(f).to_pylist()]


def load(collection: str) -> tuple[list[str], list[str], dict[str, str], Judged]:
    name = collection.removesuffix("-final")
    corpus = table(name, "corpus")
    judged: Judged = {}
    for row in table(name, "qrels"):
        if float(str(row["score"])) > 0:
            judged.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = float(str(row["score"]))
    queries = {str(r["id"]): str(r["text"]) for r in table(name, "queries") if str(r["id"]) in judged}
    if name == "JurisTCU":
        half = 1 if collection.endswith("-final") else 0
        queries = {q: t for q, t in queries.items() if crc32(q.encode()) % 2 == half}
    texts = [f"{r['title'] or ''} {r['text']}" for r in corpus]
    return [str(r["id"]) for r in corpus], texts, queries, judged


def ndcg(ranked: Sequence[str], relevant: dict[str, float], k: int = 10) -> float:
    gain = sum(relevant.get(d, 0.0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    return gain / sum(g / math.log2(i + 2) for i, g in enumerate(ideal))


def interval(differences: Sequence[float], rounds: int = 2000) -> tuple[float, float]:
    """95% bootstrap interval of the mean difference, resampling queries."""
    rng = random.Random(0)
    size = len(differences)
    means = sorted(sum(rng.choices(differences, k=size)) / size for _ in range(rounds))
    return means[int(rounds * 0.025)], means[int(rounds * 0.975)]


def evaluate(
    collection: str, ids: list[str], texts: list[str], queries: dict[str, str], judged: Judged
) -> None:
    print(f"\n{collection}: {len(ids):,} documents, {len(queries)} queries\n")
    print("| system | nDCG@10 | recall@100 | nDCG@10 difference to Snowball |\n|---|---|---|---|")
    results: dict[str, list[float]] = {}
    recalls: dict[str, float] = {}
    for system, build in SYSTEMS.items():
        rank = build(texts)
        found, recall = [], 0.0
        for query, text in queries.items():
            ranked = [ids[d] for d in rank(text)]
            found.append(ndcg(ranked, judged[query]))
            recall += sum(d in judged[query] for d in ranked) / len(judged[query])
        results[system], recalls[system] = found, recall / len(queries)
    reference = results["BM25, Snowball stems"]
    for system, found in results.items():
        differences = [a - b for a, b in zip(found, reference, strict=True)]
        low, high = interval(differences)
        mean = sum(found) / len(found)
        change = f"{sum(differences) / len(found):+.4f} ({low:+.4f} to {high:+.4f})"
        print(f"| {system} | {mean:.4f} | {recalls[system]:.4f} | {change if any(differences) else ''} |")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("collections", nargs="*", help=f"from {', '.join((*DEV, *FINAL))}")
    parser.add_argument("--final", action="store_true", help="the collections kept for the final test of 0.1")
    args = parser.parse_args()
    for collection in args.collections or (FINAL if args.final else DEV):
        started = time.perf_counter()
        evaluate(collection, *load(collection))
        print(f"\n{time.perf_counter() - started:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
