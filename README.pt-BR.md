# brseek

**BM25 para o português do Brasil: busca por palavras que entende flexões, olha o trecho certo e diz
por quê. Sem modelo, sem GPU e sem dependências.**

[English](README.md)

O BM25 é a fórmula por trás de quase toda busca por palavras e de metade de muitos sistemas de RAG.
Ele só compara palavras iguais, então, sem preparo, "**cancelar** minhas **compras**" não encontra
"**cancelamento** da **compra**". O brseek é o BM25 preparado para o português, com algumas regras
simples por cima:

```
$ brseek search "como posso cancelar minhas compras" ajuda.md
1. ajuda.md:1
   score 2.66; matched: cancelar, compras
   Prazo para o cancelamento da compra: sete dias após a entrega, sem precisar dizer o motivo. ...
```

## Resultados

Medidos **uma única vez**, com o código congelado, em duas bases que nunca foram usadas para escolher o
método. O nDCG@10 diz quão bons são os dez primeiros resultados (1,0 é perfeito):

| | [WebFAQ](https://huggingface.co/datasets/PaDaS-Lab/webfaq-retrieval): perguntas de sites | [MLDR](https://huggingface.co/datasets/Shitao/MLDR): artigos longos |
|---|---|---|
| | 1.000 perguntas, 30.000 respostas | 400 perguntas, 1.500 artigos |
| BM25 com radicais do Snowball | 0,722 | 0,889 |
| brseek 0.1 (nunca lançado) | 0,733 | 0,895 |
| **brseek 0.2** | **0,744** | **0,921** |
| ganho sobre o Snowball (intervalo de 95%) | +0,021 (+0,012 a +0,031) | +0,032 (+0,019 a +0,046) |

A referência é forte: BM25 com o mesmo redutor de palavras, sem acentos e sem palavras vazias. Nas
seis bases do [MTEB-BR](https://huggingface.co/MTEB-BR) usadas no desenvolvimento, a média vai de 0,549
para 0,582.

O que saber sobre esses números:

- **O ganho é real, mas não é uma revolução.** Ele vale mais em documentos longos e em perguntas
  escritas do jeito que as pessoas falam.
- **O brseek 0.1 não passou no teste final.** Parecia melhor no desenvolvimento e empatou com o Snowball
  no Quati e no JurisTCU. Não foi lançado, e essas bases viraram dados de desenvolvimento.
- **Um agente de IA encontrou as regras.** O [evolab](https://github.com/LeonardoPizzoquero/evolab) rodou
  60 gerações, e o vencedor superou o Snowball em 0,040 em projetos de lei da Câmara que nunca tinha
  visto. Ele tinha umas 1.000 linhas. O brseek 0.2 é uma reescrita com as cinco ideias que mantêm 80%
  do ganho no desenvolvimento. A [história completa](evolab/ptbr-retrieval/README.md) está no
  repositório, em inglês.
- Não comparei com modelos de embeddings aqui. Eles encontram sinônimos, e o brseek não.

Para reproduzir: `pip install pyarrow` e `python benchmarks/confirm.py` (ou `run.py`, para as bases de
desenvolvimento).

## Como funciona

1. **Duas visões de cada palavra**: o radical ("cancelamento" e "cancelar" têm o mesmo) e os pedaços de
   cinco letras, que resistem a erros de digitação e aproximam palavras compostas. O BM25 pontua cada
   visão, e as duas são somadas.
2. **Melhor trecho**: um documento longo é julgado pelo texto inteiro e pelas suas melhores 150 palavras.
3. **Lugar das palavras**: é melhor quando elas aparecem cedo, num trecho curto e perto umas das outras.
4. **Peso das palavras**: "gostaria", "posso" e "saber" contam menos; nomes e siglas, mais.
5. **Reforço**: palavras em comum entre os primeiros resultados sobem um pouco os parecidos.

## Instalação

```bash
pip install "brseek[mcp] @ git+https://github.com/LeonardoPizzoquero/brseek"
```

## Linha de comando

```bash
brseek search "prazo de devolução" docs/              # .txt, .md, .csv, .jsonl
brseek search "prazo de devolução" docs/ -k 10 --json
brseek index docs/ -o docs.brseek                     # salva o índice uma vez
brseek search "prazo de devolução" docs.brseek        # e busca nele muitas vezes
```

## Python

```python
from brseek import Document, Index

index = Index([Document("faq-1", "Prazo para o cancelamento da compra: sete dias.", title="Trocas")])
for hit in index.search("como cancelar minhas compras", k=5):
    print(hit.document.id, hit.score, hit.matched, hit.similar)
```

`matched` traz as palavras da pergunta encontradas em qualquer flexão; `similar`, as que só têm pedaços
em comum. A nota serve para ordenar os resultados de uma busca, não para comparar buscas. Numa busca
híbrida, junte com os embeddings pela posição, não pela nota.

## Para agentes de IA (MCP)

```bash
claude mcp add brseek -- brseek mcp
```

Ferramentas: `search_files` (arquivos, pastas ou um índice salvo) e `search_texts` (ordena uma lista de
textos). Há também uma [skill](skills/brseek/SKILL.md) e um [`llms.txt`](llms.txt).

## Limites

- **Sem sinônimos**: "carro" não encontra "automóvel". Para isso, some um modelo de embeddings.
- **Python puro, em memória**: 30 mil respostas curtas levam uns 10 s para indexar e 66 ms por busca
  (mediana, num notebook). Foi feito para milhares ou dezenas de milhares de documentos.
- As listas de palavras são do português do Brasil. O WebFAQ também tem páginas de Portugal, mas não
  medi essa parte separadamente.

## Desenvolvimento

Veja o [AGENTS.md](AGENTS.md). Licença MIT.
