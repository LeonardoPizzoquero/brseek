# brseek

[![ci](https://github.com/LeonardoPizzoquero/brseek/actions/workflows/ci.yml/badge.svg)](https://github.com/LeonardoPizzoquero/brseek/actions/workflows/ci.yml)

**BM25 for Brazilian Portuguese: keyword search that understands inflections, looks at the right
passage and says why. No model, no GPU, no dependencies.**

[Português](README.pt-BR.md)

BM25 is the ranking behind most keyword search, and half of many RAG systems. It only compares equal
words, so out of the box "**cancelar** minhas **compras**" does not find "**cancelamento** da
**compra**". brseek is BM25 prepared for Portuguese, with a few simple rules on top:

```
$ brseek search "como posso cancelar minhas compras" ajuda.md
1. ajuda.md:1
   score 2.66; matched: cancelar, compras
   Prazo para o cancelamento da compra: sete dias após a entrega, sem precisar dizer o motivo. ...
```

## Results

Measured **once**, with the code frozen, on two collections never used to choose the method.
nDCG@10 says how good the first ten results are (1.0 is perfect):

| | [WebFAQ](https://huggingface.co/datasets/PaDaS-Lab/webfaq-retrieval): questions from websites | [MLDR](https://huggingface.co/datasets/Shitao/MLDR): long articles |
|---|---|---|
| | 1,000 queries, 30,000 answers | 400 queries, 1,500 articles |
| BM25 with Snowball stems | 0.722 | 0.889 |
| brseek 0.1 (never released) | 0.733 | 0.895 |
| **brseek 0.2** | **0.744** | **0.921** |
| gain over Snowball (95% interval) | +0.021 (+0.012 to +0.031) | +0.032 (+0.019 to +0.046) |

The reference is a strong one: BM25 with the same Portuguese stemmer, without accents or function
words. On the six [MTEB-BR](https://huggingface.co/MTEB-BR) collections used for development, the mean
goes from 0.549 to 0.582.

What to know about these numbers:

- **The gain is real, but it is not a revolution.** It is worth the most on long documents and on
  questions written the way people talk.
- **brseek 0.1 failed its final test.** It looked better in development and then tied with Snowball
  on Quati and JurisTCU. It was not released, and those collections became development data.
- **An AI agent found the rules.** [evolab](https://github.com/LeonardoPizzoquero/evolab) ran 60
  generations; the winner beat Snowball by 0.040 on bills from the Chamber of Deputies that it had
  never seen. It had about 1,000 lines. brseek 0.2 is a rewrite with the five ideas that keep 80% of
  its gain in development. The [whole story](evolab/ptbr-retrieval/README.md) is in the repository.
- It was not compared with embedding models here. They find synonyms, which brseek does not.

Reproduce with `pip install pyarrow` and `python benchmarks/confirm.py` (or `run.py`, for the
development collections).

## How it works

1. **Two views of each word**: its stem ("cancelamento" and "cancelar" share one) and its pieces of
   five letters, which survive typos and join compounds. BM25 scores each view, and they are added.
2. **Best passage**: a long document is judged by its whole text and by its best 150 words.
3. **Place of the words**: it is better if they come early, in one short span, and close to each other.
4. **Weight of the words**: "gostaria", "posso" and "saber" count less; names and acronyms, more.
5. **Feedback**: words shared by the first results bring related results up a little.

## Install

```bash
pip install "brseek[mcp] @ git+https://github.com/LeonardoPizzoquero/brseek"
```

## CLI

```bash
brseek search "prazo de devolução" docs/              # .txt, .md, .csv, .jsonl
brseek search "prazo de devolução" docs/ -k 10 --json
brseek index docs/ -o docs.brseek                     # save the index once
brseek search "prazo de devolução" docs.brseek        # and search it many times
```

## Python

```python
from brseek import Document, Index

index = Index([Document("faq-1", "Prazo para o cancelamento da compra: sete dias.", title="Trocas")])
for hit in index.search("como cancelar minhas compras", k=5):
    print(hit.document.id, hit.score, hit.matched, hit.similar)

index.save("faq.brseek")
index = Index.load("faq.brseek")
```

`matched` has the query words found in any inflection; `similar`, the ones that only share pieces.
Scores order the results of one search and mean nothing between searches. In a hybrid search, fuse
with the embeddings by rank, not by score.

## For AI agents (MCP)

```bash
claude mcp add brseek -- brseek mcp
```

| Tool | What it does |
|---|---|
| `search_files(query, paths, k?)` | the best passages of files, folders or a saved index |
| `search_texts(query, texts, k?)` | ranks a list of texts, for example what another search returned |

There is also a [skill](skills/brseek/SKILL.md) and an [`llms.txt`](llms.txt).

## Limits

- **No synonyms**: "carro" does not find "automóvel". For that, add an embedding model.
- **Pure Python, in memory**: 30,000 short answers take about 10 s to index and 66 ms per search
  (median, on a laptop). It is made for thousands or tens of thousands of documents. For millions,
  use a search engine and take the ideas.
- The word lists are for Brazilian Portuguese. WebFAQ also has pages from Portugal, and it works there,
  but it was not measured separately.

## Development

See [AGENTS.md](AGENTS.md). MIT license.
