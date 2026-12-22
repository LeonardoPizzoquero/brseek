"""brseek 0.2 on two collections that were never used to choose the method.

    python benchmarks/confirm.py             # downloads about 180 MB to .data/

- WebFAQ, Portuguese: questions and answers from websites. 1,000 test queries, 30,000 answers.
- MLDR, Portuguese: long Wikipedia articles, questions written by a model. 400 queries, 1,500 articles.

The samples have every relevant document and random others, always the same ones (seed 0). They were
measured once for 0.2, with the code frozen: they are not for tuning.
"""

from __future__ import annotations

import gzip
import json
import random
import urllib.request
from typing import Any

from run import DATA, Judged, evaluate

SITE = "https://huggingface.co/datasets"
WEBFAQ = f"{SITE}/PaDaS-Lab/webfaq-retrieval/resolve/main/por"
MLDR = f"{SITE}/Shitao/MLDR/resolve/main/mldr-v1.0-pt"


def rows(url: str) -> list[dict[str, Any]]:
    path = DATA / "confirm" / url.split("/resolve/main/")[1].replace("/", "-")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    raw = path.read_bytes()
    text = (gzip.decompress(raw) if path.suffix == ".gz" else raw).decode("utf-8")
    return [json.loads(line) for line in text.split("\n") if line.strip()]


def sample(name: str, corpus: dict[str, str], queries: dict[str, str], judged: Judged, size: int) -> None:
    rng = random.Random(0)
    needed = {document for query in queries for document in judged[query]}
    others = rng.sample(sorted(corpus.keys() - needed), max(0, size - len(needed)))
    ids = sorted(needed.union(others))
    rng.shuffle(ids)
    evaluate(name, ids, [corpus[i] for i in ids], queries, judged)


def webfaq() -> None:
    corpus = {r["_id"]: f"{r.get('title') or ''} {r['text']}" for r in rows(f"{WEBFAQ}/corpus.jsonl")}
    judged: Judged = {}
    for r in rows(f"{WEBFAQ}/qrels-test.jsonl"):
        if float(r["score"]) > 0:
            judged.setdefault(r["query-id"], {})[r["corpus-id"]] = 1.0
    found = sorted((r["_id"], r["text"]) for r in rows(f"{WEBFAQ}/queries-test.jsonl") if r["_id"] in judged)
    sample("WebFAQ", corpus, dict(random.Random(0).sample(found, 1000)), judged, 30_000)


def mldr() -> None:
    corpus = {r["docid"]: r["text"] for r in rows(f"{MLDR}/corpus.jsonl.gz")}
    queries: dict[str, str] = {}
    judged: Judged = {}
    for split in ("dev", "test"):
        for r in rows(f"{MLDR}/{split}.jsonl.gz"):
            queries[r["query_id"]] = r["query"]
            judged[r["query_id"]] = {p["docid"]: 1.0 for p in r["positive_passages"]}
    sample("MLDR", corpus, queries, judged, 1500)


if __name__ == "__main__":
    webfaq()
    mldr()
