"""Build the collections from public datasets (needs pyarrow for the ones in Parquet).

dev:     FaQuAD-IR, FAQ of the Central Bank, MedPT, BR-TaxQA-R, JurisTCU and Quati, from MTEB-BR.
         Quati keeps every judged passage and a fixed sample of the others, 12,000 in all.
holdout: Ulysses-RFCorpus and NormasTCU, judged by people. Never used to develop brseek. Ulysses
         keeps every judged document and a fixed sample of the others, 15,000 in all.

Each collection becomes ``<split>/<name>.json`` (documents and queries) and
``truth/<split>/<name>.json`` (relevant documents of each query, with grades). Files are read from
``$RETRIEVAL_DATA_DIR`` if set, or downloaded to ``data_dir/raw``, and stay local.
"""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path
from typing import Any
from zlib import crc32

HUB = "https://huggingface.co"
DEV = ("FaQuADIR", "FaqBacenRetrieval", "MedPTRetrieval", "BRTaxQAR", "JurisTCU", "Quati")
HOLDOUT = ("Ulysses-RFCorpus", "normas-tcu")
SAMPLES = {
    "Quati": 12_000,
    "Ulysses-RFCorpus": 15_000,
}  # every judged document and a fixed sample of the others
Row = dict[str, Any]


def _raw(data_dir: Path) -> Path:
    return Path(os.environ.get("RETRIEVAL_DATA_DIR") or data_dir / "raw")


def _parquet(folder: Path, name: str, part: str) -> list[Row]:
    import pyarrow.parquet as pq  # noqa: PLC0415 - only needed to build the data

    if not list(folder.glob(f"{part}-*.parquet")):
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{HUB}/api/datasets/MTEB-BR/{name}/parquet") as response:
            urls = next(iter(json.load(response)[part].values()))
        for i, url in enumerate(urls):
            urllib.request.urlretrieve(url, folder / f"{part}-{i}.parquet")
    return [row for f in sorted(folder.glob(f"{part}-*.parquet")) for row in pq.read_table(f).to_pylist()]


def _json_lines(folder: Path, name: str, file: str) -> list[Row]:
    path = folder / file.replace("/", "-")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"{HUB}/datasets/ufca-llms/{name}/resolve/main/{file}", path)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def _id(row: Row) -> str:
    return str(row["id"] if "id" in row else row["_id"])


def _write(
    data_dir: Path, split: str, name: str, corpus: list[Row], queries: list[Row], qrels: list[Row]
) -> None:
    judged: dict[str, dict[str, float]] = {}
    for row in qrels:
        if float(row["score"]) > 0:
            judged.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = float(row["score"])
    if name in SAMPLES:
        kept = {d for relevant in judged.values() for d in relevant} | {str(r["corpus-id"]) for r in qrels}
        others = sorted((r for r in corpus if _id(r) not in kept), key=lambda r: crc32(_id(r).encode()))
        sampled = kept | {_id(r) for r in others[: max(0, SAMPLES[name] - len(kept))]}
        corpus = [r for r in corpus if _id(r) in sampled]
    position = {_id(r): i for i, r in enumerate(corpus)}
    texts, truth = [], []
    for query in queries:
        relevant = {position[d]: g for d, g in judged.get(_id(query), {}).items() if d in position}
        if relevant:
            texts.append(str(query["text"]))
            truth.append(sorted(relevant.items()))
    documents = [[str(r.get("title") or ""), str(r["text"] or "")] for r in corpus]
    for folder, content in (
        (data_dir / split, {"docs": documents, "queries": texts}),
        (data_dir / "truth" / split, truth),
    ):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.json").write_text(json.dumps(content, ensure_ascii=False), encoding="utf-8")


def prepare(data_dir: Path) -> None:
    data_dir = Path(data_dir)
    raw = _raw(data_dir)
    for name in DEV:
        corpus, queries, qrels = (_parquet(raw / name, name, part) for part in ("corpus", "queries", "qrels"))
        _write(data_dir, "dev", name, corpus, queries, qrels)
    for name in HOLDOUT:
        files = ("corpus.jsonl", "queries.jsonl", "qrels/test.jsonl")
        corpus, queries, qrels = (_json_lines(raw / name, name, file) for file in files)
        _write(data_dir, "holdout", name, corpus, queries, qrels)
