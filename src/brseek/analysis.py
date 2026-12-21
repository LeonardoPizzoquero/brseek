"""Text to search terms: words without accents or function words, their stems, and their pieces."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from brseek.stemmer import stem

WORD = re.compile(r"\w+")
PIECE = 5  # letters in each piece of a word

# Articles, prepositions, pronouns, forms of "ser" and question words
STOPWORDS = frozenset(
    """
    a o as os um uma uns umas de do da dos das em no na nos nas ao aos à às por pelo pela pelos pelas para
    pra com sem e ou que se é são foi ser como mais mas não qual quais quando onde quem sobre entre até sua
    seu suas seus este esta isso isto esse essa me eu ele ela eles elas você já também há
    """.split()
)


@lru_cache(maxsize=1 << 18)
def fold(word: str) -> str:
    """Without accents: "ação" -> "acao"."""
    return "".join(c for c in unicodedata.normalize("NFD", word) if not unicodedata.combining(c))


def words(text: str) -> list[str]:
    """Lowercase words, without function words."""
    return [w for w in WORD.findall(text.lower()) if w not in STOPWORDS]


@lru_cache(maxsize=1 << 18)
def stem_term(word: str) -> str:
    return fold(stem(word))


@lru_cache(maxsize=1 << 18)
def pieces(word: str) -> tuple[str, ...]:
    """Overlapping runs of letters, with the limits of the word marked: "compras" -> "_comp",
    "compr", "ompra", "mpras", "pras_". They match related words that stems keep apart, compound
    words and typos."""
    marked = f"_{fold(word)}_"
    return tuple(marked[i : i + PIECE] for i in range(max(1, len(marked) - PIECE + 1)))
