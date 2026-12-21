"""The Snowball stemmer for Portuguese, in pure Python.

Follows the published algorithm (https://snowballstem.org/algorithms/portuguese/stemmer.html).
The tests compare it with stems produced by the reference implementation.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

VOWELS = frozenset("aeiouáéíóúâêô")

# Step 1: suffixes deleted when they are in R2
STANDARD = (
    "eza", "ezas", "ico", "ica", "icos", "icas", "ismo", "ismos", "ável", "ível", "ista", "istas", "oso",
    "osa", "osos", "osas", "amento", "amentos", "imento", "imentos", "adora", "ador", "aça~o", "adoras",
    "adores", "aço~es", "ante", "antes", "ância",
)  # fmt: skip
OTHER_ENDINGS = (
    "logia", "logias", "ução", "uça~o", "uço~es", "ência", "ências", "amente", "mente", "idade", "idades",
    "iva", "ivo", "ivas", "ivos", "ira", "iras",
)  # fmt: skip
VERB = (
    "ada", "ida", "ia", "aria", "eria", "iria", "ará", "ara", "erá", "era", "irá", "ava", "asse", "esse",
    "isse", "aste", "este", "iste", "ei", "arei", "erei", "irei", "am", "iam", "ariam", "eriam", "iriam",
    "aram", "eram", "iram", "avam", "em", "arem", "erem", "irem", "assem", "essem", "issem", "ado", "ido",
    "ando", "endo", "indo", "ara~o", "era~o", "ira~o", "ar", "er", "ir", "as", "adas", "idas", "ias",
    "arias", "erias", "irias", "arás", "aras", "erás", "eras", "irás", "avas", "es", "ardes", "erdes",
    "irdes", "ares", "eres", "ires", "asses", "esses", "isses", "astes", "estes", "istes", "is", "ais",
    "eis", "íeis", "aríeis", "eríeis", "iríeis", "áreis", "areis", "éreis", "ereis", "íreis", "ireis",
    "ásseis", "ésseis", "ísseis", "áveis", "ados", "idos", "ámos", "amos", "íamos", "aríamos", "eríamos",
    "iríamos", "áramos", "éramos", "íramos", "ávamos", "emos", "aremos", "eremos", "iremos", "ássemos",
    "êssemos", "íssemos", "imos", "armos", "ermos", "irmos", "eu", "iu", "ou", "ira", "iras",
)  # fmt: skip


def _longest_first(suffixes: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted(set(suffixes), key=len, reverse=True))


_STEP_1 = _longest_first((*STANDARD, *OTHER_ENDINGS))
_STEP_2 = _longest_first(VERB)
_STANDARD = frozenset(STANDARD)


def _after_vowel_consonant(word: str, start: int) -> int:
    """Index after the first consonant that follows a vowel, from ``start``."""
    for i in range(start + 1, len(word)):
        if word[i] not in VOWELS and word[i - 1] in VOWELS:
            return i + 1
    return len(word)


def _rv(word: str) -> int:
    if len(word) < 3:
        return len(word)
    if word[1] not in VOWELS:
        return next((i + 1 for i in range(2, len(word)) if word[i] in VOWELS), len(word))
    if word[0] in VOWELS:
        return next((i + 1 for i in range(2, len(word)) if word[i] not in VOWELS), len(word))
    return 3


def _suffix(word: str, suffixes: Sequence[str]) -> str:
    return next((s for s in suffixes if word.endswith(s)), "")


def _standard_suffix(word: str, r1: int, r2: int, rv: int) -> str:  # noqa: PLR0911 - one per ending
    """Step 1: noun, adjective and adverb endings. Returns the word unchanged if none applies."""
    suffix = _suffix(word, _STEP_1)
    at = len(word) - len(suffix)
    stem = word[:at]
    in_r2 = at >= r2

    def drop(stem: str, endings: Sequence[str]) -> str:
        ending = _suffix(stem, endings)
        return stem[: len(stem) - len(ending)] if ending and len(stem) - len(ending) >= r2 else stem

    if not suffix:
        return word
    if suffix in _STANDARD:
        return stem if in_r2 else word
    if suffix.startswith("logia"):
        return f"{stem}log" if in_r2 else word
    if suffix.startswith("uç"):
        return f"{stem}u" if in_r2 else word
    if suffix.startswith("ência"):
        return f"{stem}ente" if in_r2 else word
    if suffix == "amente":
        if at < r1:
            return word
        shorter = drop(stem, ("iv", "os", "ic", "ad"))
        return drop(shorter, ("at",)) if stem.endswith("iv") and shorter != stem else shorter
    if suffix in ("ira", "iras"):
        return f"{stem}ir" if at >= rv and stem.endswith("e") else word
    if not in_r2:
        return word
    before = {
        "mente": ("ante", "avel", "ível"),
        "idade": ("abil", "ic", "iv"),
        "idades": ("abil", "ic", "iv"),
    }
    return drop(stem, before.get(suffix, ("at",)))


@lru_cache(maxsize=1 << 18)
def stem(word: str) -> str:
    """The stem of a lowercase Portuguese word: "cancelamento" and "cancelar" give "cancel"."""
    word = word.replace("ã", "a~").replace("õ", "o~")
    rv = _rv(word)
    r1 = _after_vowel_consonant(word, 0)
    r2 = _after_vowel_consonant(word, r1)
    original = word
    word = _standard_suffix(word, r1, r2, rv)
    if word == original:
        suffix = next((s for s in _STEP_2 if word.endswith(s) and len(word) - len(s) >= rv), "")
        word = word[: len(word) - len(suffix)]
    if word != original:
        if word.endswith("ci") and len(word) - 1 >= rv:
            word = word[:-1]
    else:
        suffix = _suffix(word, ("os", "a", "i", "o", "á", "í", "ó"))
        if suffix and len(word) - len(suffix) >= rv:
            word = word[: len(word) - len(suffix)]
    if word.endswith(("e", "é", "ê")) and len(word) - 1 >= rv:
        word = word[:-1]
        if word.endswith(("gu", "ci")) and len(word) - 1 >= rv:
            word = word[:-1]
    elif word.endswith("ç"):
        word = f"{word[:-1]}c"
    return word.replace("a~", "ã").replace("o~", "õ")
