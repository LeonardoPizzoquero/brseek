# ptbr-retrieval

Given a question in Brazilian Portuguese and a collection of documents, put the right documents at
the top. No model, no downloads, only the standard library: this is the word-based half of a search
engine or a RAG system. The baseline is brseek 0.1.

## Contract

One Python file with:

```python
class Engine:
    def __init__(self, docs: list[tuple[str, str]]) -> None:
        """Index a collection of (title, text). The title is often empty."""

    def search(self, query: str) -> list[int]:
        """Positions in ``docs`` of up to 100 documents, best first, without repeats."""
```

- The engine is built once per collection and never sees the judgments. Queries come one at a time.
- You may import `brseek.analysis` (words, stems, pieces, stopwords), `brseek.index` and
  `brseek.stemmer`, plus `collections itertools heapq math bisect functools operator re unicodedata
  typing dataclasses array string difflib random`.
- At most 150 s of CPU per collection, building and searching. The baseline takes under 12 s on each.

## Score (higher is better)

Mean of nDCG@10 over the collections, each one with the same weight. The feedback shows nDCG@10,
recall@100 and how often the first result is right for each collection, and where the best document of
the failed queries ended up. It never quotes a query or a document.

## Splits

- **dev** (scored here): six collections from [MTEB-BR](https://huggingface.co/MTEB-BR). They are very
  different, and a good engine must do well on all of them:

  | collection | documents | queries | what it is |
  |---|---|---|---|
  | FaQuADIR | 244 paragraphs | 900 | questions about higher education |
  | FaqBacenRetrieval | 1,673 answers | 373 | questions to the Central Bank |
  | MedPTRetrieval | 500 answers | 500 | patients asking doctors |
  | BRTaxQAR | 478 long legal texts | 598 | tax questions |
  | JurisTCU | 16,045 short summaries | 150 | court decisions, from keywords to full questions |
  | Quati | 12,000 web passages | 49 | everyday questions |

- **holdout** (hidden; a human runs `evolab validate`): other collections, judged by people, some with
  much longer documents. Rules fitted to one collection above will not survive it.

## What is known so far

- brseek 0.1 (stems + 5-letter pieces) beat BM25 with Snowball stems on five development collections,
  but **not** on the two that were kept for its final test (half of JurisTCU: +0.009, not significant;
  Quati: -0.003). Those two are now development data. It was not released.
- Changing k1, b and the weight of the pieces does not help: every combination ends near the same mean.
- Most failures are of order: the best document is found, but ranked 11 to 100.

## Setup

Building the data needs `pyarrow` and downloads about 700 MB, or reads `$RETRIEVAL_DATA_DIR`. The files
stay local.
