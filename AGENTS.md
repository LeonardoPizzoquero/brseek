# AGENTS.md

Guidance for AI coding agents (and humans) working **on** this repository.
To **use** brseek as a tool, read [`llms.txt`](llms.txt) and the [skill](skills/brseek/SKILL.md).

## Project in one paragraph

brseek searches Brazilian Portuguese text by its words, with no model and no dependencies. It adds
BM25 on stems and BM25 on pieces of words, looks at whole documents and at their best passage, and
then considers where the words are. It is the keyword half of a search engine or a RAG system. It
ships a Python API, a CLI and an MCP server.

## Setup

```bash
python -m venv .venv && . .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[mcp,dev]"
```

## Checks (all must pass before a commit)

| Command | What it checks |
|---|---|
| `ruff check .` | lint |
| `ruff format --check .` | formatting (run `ruff format .` to fix) |
| `mypy` | strict type checking of `src/brseek` |
| `pytest --cov` | tests; fails below 90% coverage |
| `python benchmarks/run.py` | ranking quality on the development collections; run after any ranking change (needs `pyarrow`) |

CI runs lint and types on Python 3.13, and tests on Linux and Windows with Python 3.11 and 3.13,
and on macOS with Python 3.13 only.

## Layout

| Path | Contents |
|---|---|
| `src/brseek/stemmer.py` | the Snowball stemmer for Portuguese; must give exactly its results |
| `src/brseek/analysis.py` | words, function words, stems, pieces |
| `src/brseek/query.py` | what each word of a question is worth: names, words used only to ask |
| `src/brseek/bm25.py` | BM25 over documents and passages |
| `src/brseek/placement.py` | where the words are: early, in one short span, close to each other |
| `src/brseek/index.py` | `Index`: puts the parts together, feedback, explanations, save and load |
| `src/brseek/files.py` | reads .txt, .md, .csv, .jsonl |
| `src/brseek/cli.py`, `mcp_server.py` | CLI and MCP tools |
| `benchmarks/run.py` | brseek against plain BM25 on public collections, downloaded to `.data/` |
| `benchmarks/confirm.py` | two collections kept out of tuning; measured once per release, on frozen code |
| `evolab/ptbr-retrieval/` | evolab problem for the ranking, with the results of each round |
| `examples/evolab/` | evolved programs, kept as the agent wrote them |

## Conventions

- **English only in code**; Portuguese only as data (word lists, examples) and in `README.pt-BR.md`.
- **The library has no dependencies.** `mcp` is optional and imported only by the server.
- **Every result says why**: which words matched and which are only similar.
- **Benchmark honesty**: tune on the development collections only. A collection used once for a final
  test is spent: say so in the README, and find a new one for the next claim. Report what failed too.
- **Compare with a strong reference**: BM25 with Snowball stems, never only plain BM25.
- The collections are never committed.
- Changing what is stored in an index means changing `FORMAT` in `index.py`.
- Types: full annotations; `mypy --strict` must pass. Conventional Commits.

## Definition of done

1. All checks above pass. 2. New behaviour has tests; fixes have a regression test.
3. README (both languages), `llms.txt` and the skill updated if the CLI or MCP surface changed.
