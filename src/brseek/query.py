"""What each word of a question is worth: names more, words that people only use to ask less."""

from __future__ import annotations

from brseek.analysis import STOPWORDS, WORD, fold, words

ASKING_WEIGHT = 0.25
NAME_WEIGHT = 1.3

# Words that people use to ask, not to say what they are asking about (without accents). They are
# rare in formal texts, so BM25 alone would take them for important words.
ASKING = frozenset(
    """
    gostaria queria quero quer quis querendo querem sabe sabia saber saberia sei posso pode podem podia
    poderia poderiam podemos podendo consigo consegue conseguir conseguem conseguiria devo deve devem
    devemos deveria deveriam fazer faz faco feito fiz fez fazem fazendo tenho tem temos ter tinha tendo
    tive teve tiver tivesse tido tinham tenha estou estao estava estar esteja estiver estive esteve
    estavam estamos sou era sera seria sido sendo seja sejam fosse fossem foram eram serem serao seriam
    somos preciso precisa precisam precisaria ficar fica ficam ficou fiquei ficando dar dou deu dao
    vou vai vao ir indo iria ha havia existe existem possivel significa acontece acontecer aconteceu
    ocorre dizer diz dizem disse ajudar entender explicar explique acho acha achei favor
    meu minha meus minhas nosso nossa nossos nossas algum alguma alguns algumas muito muita muitos
    muitas pouco pouca tudo nada todo toda todos todas cada qualquer quaisquer outro outra outros outras
    mesmo mesma mesmos mesmas alguem ninguem algo porque entao ainda apenas so tambem aqui ai la ola oi
    obrigado obrigada lhe lhes nos vos dele dela deles delas aquele aquela aquilo esses essas estes
    estas num numa cujo cuja quanto quantos quanta quantas nem pois
    disso disto nisso nisto desse dessa desses dessas deste desta destes destas nesse nessa nesses
    nessas neste nesta nestes nestas nele nela neles nelas daquele daquela naquele naquela voces comigo
    agora hoje sempre nunca depois antes assim porem caso coisa coisas vez vezes ate
    """.split()
)


def weigh(query: str) -> list[tuple[str, float]]:
    """The words of a query, in order, with their weights."""
    named = names(query)
    return [
        (w, ASKING_WEIGHT if fold(w) in ASKING else NAME_WEIGHT if w in named else 1.0) for w in words(query)
    ]


def names(query: str) -> set[str]:
    """Acronyms, and words with a capital letter in the middle of a sentence, in lowercase. If most
    words have capitals, they say nothing about names."""
    found: set[str] = set()
    seen = 0
    for match in WORD.finditer(query):
        word, lower = match.group(), match.group().lower()
        if lower in STOPWORDS:
            continue
        seen += 1
        before = query[: match.start()].rstrip(" \"'(")
        inside = bool(before) and before[-1] not in ".?!:;\n"
        acronym = len(word) > 1 and word.isupper()
        if (acronym or (inside and word[0].isupper())) and fold(lower) not in ASKING:
            found.add(lower)
    return found if 2 * len(found) <= seen else set()
