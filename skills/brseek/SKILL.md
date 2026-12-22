---
name: brseek
description: Search Brazilian Portuguese documents, FAQs, laws or spreadsheets by their words with the brseek MCP tools. Use when the user asks to find something in Portuguese files or texts, needs the passages that answer a question before writing it, or wants keyword search or the BM25 half of a RAG system in Portuguese.
---

# Search in Portuguese with brseek

1. Pick the tool:
   - files or folders: `search_files(query, paths, k)`
   - texts you already have: `search_texts(query, texts, k)`
2. Write the query in plain Portuguese with the words that matter. Inflections, accents and small typos
   are handled; **synonyms are not**. If nothing fits, try again with the words that the documents
   would use ("rescisão" for "fim do contrato").
3. Read `matched` before trusting a result: a hit with only `similar` words is weak.
4. Answer from the text of the results and cite their id (file:line). If no result answers the
   question, say so.

If the same large folder is searched many times, save an index once (`brseek index docs/ -o
docs.brseek`) and pass that file as the path.
