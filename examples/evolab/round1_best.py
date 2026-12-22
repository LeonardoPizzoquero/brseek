"""Best program of the first evolab round on ptbr-retrieval, exactly as the agent (Claude Opus 5.6) wrote it.

Kept as a record: src/brseek has a smaller version of it. See evolab/ptbr-retrieval/README.md.

Stems, pieces, exact words, related stems and a cosine that trusts rare words more, each judged by
the whole document and by its best passage, the words that the collection uses together with those of
the query, plus where the matches are (close together, in one short span, early in the document), how
many of the query words have their usual company in the best passage, and light feedback. The question
and the best passage are also compared by their topics: a few dozen directions, found by a truncated
decomposition of the collection, where words used in the same contexts are near even if they never
appear together. What is learned from the collection (company and topics) counts as much as the
collection is large: a small one shows too few contexts to learn from. The topics of a question, which
has few words, are completed with those of the first documents. Where a document lacks a word of the
query, its closest stand-in there takes its place: a stem written almost the same way or, for less, one
that the collection uses together with it. Query words weigh by their role: words used only to ask
weigh less, names and acronyms weigh more. At the end the first documents vote for each other: one that
says the same as other good ones, apart from the words of the query, goes up."""

from __future__ import annotations

import heapq
import math
import random
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
from operator import itemgetter, mul

from brseek.analysis import PIECE, STOPWORDS, WORD, fold, pieces, stem_term, words

K1 = 1.2
B = 0.75
SLOPE = 0.75  # how much the cosine corrects for the size of the document

PASSAGE = 150  # content words in each passage
HEAD = 30  # words of the title repeated in each passage
WINDOW = 8  # content words between two query words that still count as close
HALF_SPAN = 20  # a span, about two sentences, has twice this many content words
LEAD = 20  # a word that first appears here is worth half of one that opens the document
MAX_PIECE_TOKENS = 5_000_000  # above this, passages are not indexed by pieces

W_PIECES = 0.9
W_RELATED = 0.3
W_EXACT = 0.3
W_COSINE = 0.4
W_ASSOCIATED = 0.3
W_NEAR = 0.5
W_SPAN = 0.3
W_LEAD = 0.25
W_CONTEXT = 0.35
W_TOPICS = 0.4
W_FEEDBACK = 0.25
W_VOTES = 0.3

SIMILAR = 0.5  # least similarity between two stems that count as related
MAX_RELATED = 12

BLOCK = 100  # content words in each block where words are counted as used together
MAX_BLOCKS = 400  # blocks of each word that are read to find its associates
MAX_ASSOCIATES = 100  # associates kept for each word
ASSOCIATED_TERMS = 20  # associates of the whole query that are searched
HALF_TRUST = 0.1  # mean association with the query that is worth half of the weight
SHORT = 20  # different stems added to the size of a passage, so that tiny ones do not win
HALF_LEARNED = 1000  # blocks in a collection whose contexts are worth half of the weight

TOPICS = 80  # most directions that describe the collection
BLOCKS_PER_TOPIC = 5  # small collections have fewer directions
LEAST_TOPICS = 8  # with fewer directions than this, topics say nothing
TOPIC_ROUNDS = 3  # power iterations
MAX_CELLS = 1_000_000  # words of the sample of blocks from which topics are learned
MAX_WORK = 64_000_000  # most cells times directions
LEAST_ALIKE = 0.3  # when even the best passage is less similar than this, topics count less
TOPIC_DOCS = 5  # first documents that complete the topics of the query
TOPIC_SHARE = 0.3  # part of the topics of the query that comes from them

STAND_IN_ASSOCIATES = 10  # associates that can take the place of a missing word
ASSOCIATE_STRENGTH = 0.5  # an associate is worth this much of its association with the word

RERANK = 150
FEEDBACK_DOCS = 8
FEEDBACK_TERMS = 30
COMMON = 0.2  # words in more than this part of the collection do not expand a query
FEW = 20  # collections smaller than this say nothing about which words go together

VOTERS = 60  # first documents that are compared with each other
NEIGHBOURS = 8  # most similar documents that vote for each one
PROFILE = 50  # heaviest stems that describe a document when it is compared
HALF_VOTES = 0.5  # sum of similarities that is worth half of the votes
LEAST_VOTES = 0.2  # when even the best document has fewer votes than this, all votes count less

# Words that people use to ask, not to say what they are asking about (without accents). They are rare
# in formal texts, so their idf alone would make them look important.
LIGHT = frozenset(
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
LIGHT_WEIGHT = 0.25
LIGHT_STEMS = frozenset(stem_term(w) for w in LIGHT)
NAME_WEIGHT = 1.3  # names and acronyms say what the question is about

MAX_COUNT = 255  # more repetitions than this change nothing
LOGS = [0.0] + [1.0 + math.log(n) for n in range(1, MAX_COUNT + 1)]


def names(query: str) -> set[str]:
    """Acronyms and words with a capital letter in the middle of a sentence, in lowercase. Queries
    where most words have capitals say nothing about names."""
    found: set[str] = set()
    seen = 0
    for match in WORD.finditer(query):
        word = match.group()
        lower = word.lower()
        if lower in STOPWORDS:
            continue
        seen += 1
        if fold(lower) in LIGHT:
            continue
        if len(word) > 1 and word.isupper():
            found.add(lower)
        elif word[0].isupper():
            before = query[: match.start()].rstrip(" \"'(")
            if before and before[-1] not in ".?!:;\n":
                found.add(lower)
    return found if 2 * len(found) <= seen else set()


def scaled(scores: dict[int, float]) -> dict[int, float]:
    best = max(scores.values(), default=0.0)
    return {d: s / best for d, s in scores.items()} if best > 0 else {}


class View:
    """Inverted index with BM25 for one kind of term; queries are weighted terms."""

    def __init__(self) -> None:
        self.postings: dict[str, tuple[array, array]] = {}
        self.lengths = array("I")
        self.norms: list[float] = []
        self.sizes: list[float] = []
        # BM25 of the terms already searched, alone and together with their related ones
        self.alone: dict[str, tuple[array, array]] = {}
        self.grouped: dict[str, tuple[array, array]] = {}

    def add(self, terms: list[str]) -> None:
        unit = len(self.lengths)
        self.lengths.append(len(terms))
        postings = self.postings
        for term, count in Counter(terms).items():
            entry = postings.get(term)
            if entry is None:
                entry = postings[term] = (array("I"), array("I"))
            entry[0].append(unit)
            entry[1].append(count if count < MAX_COUNT else MAX_COUNT)

    def finish(self) -> None:
        average = (sum(self.lengths) / max(1, len(self.lengths))) or 1.0
        self.norms = [K1 * (1 - B + B * n / average) for n in self.lengths]

    def finish_cosine(self) -> None:
        """The size of each document as a vector of log(count) * idf, pulled towards the average."""
        squares = [0.0] * len(self.lengths)
        for units, counts in self.postings.values():
            square = self.rarity(len(units)) ** 2
            for unit, count in zip(units, counts):
                squares[unit] += square * LOGS[count] ** 2
        sizes = [math.sqrt(s) for s in squares]
        average = (sum(sizes) / max(1, len(sizes))) or 1.0
        self.sizes = [(1 - SLOPE) * average + SLOPE * s for s in sizes]

    def df(self, term: str) -> int:
        entry = self.postings.get(term)
        return len(entry[0]) if entry else 0

    def rarity(self, df: float) -> float:
        return math.log(1 + (len(self.lengths) - df + 0.5) / (df + 0.5))

    def idf(self, term: str) -> float:
        return self.rarity(self.df(term))

    def _gains(self, term: str, related) -> tuple[array, array]:
        """The units that have the term, or one related to it, and its BM25 in each of them."""
        cache = self.grouped if related else self.alone
        known = cache.get(term)
        if known is not None:
            return known
        norms = self.norms
        group = related(term) if related else ((term, 1.0),)
        entries = [(self.postings[t], s * s) for t, s in group if t in self.postings]
        if not entries:
            result = (array("I"), array("d"))
        elif len(entries) == 1 and entries[0][1] == 1.0:
            units, counts = entries[0][0]
            idf = self.rarity(len(units))
            result = (units, array("d", [idf * c / (c + norms[u]) for u, c in zip(units, counts)]))
        else:
            amounts: defaultdict[int, float] = defaultdict(float)
            for (some, repeated), strength in entries:
                for unit, count in zip(some, repeated):
                    amounts[unit] += strength * count
            idf = self.rarity(sum(a if a < 1.0 else 1.0 for a in amounts.values()))
            result = (
                array("I", list(amounts)),
                array("d", [idf * a / (a + norms[u]) for u, a in amounts.items()]),
            )
        cache[term] = result
        return result

    def scores(self, weights: dict[str, float], related=None) -> dict[int, float]:
        """BM25. With ``related``, each word and its related ones count as one single term."""
        total: defaultdict[int, float] = defaultdict(float)
        for term, times in weights.items():
            units, gains = self._gains(term, related)
            for unit, gain in zip(units, gains):
                total[unit] += times * gain
        return total

    def cosine(self, weights: dict[str, float]) -> dict[int, float]:
        sizes = self.sizes
        total: defaultdict[int, float] = defaultdict(float)
        for term, times in weights.items():
            entry = self.postings.get(term)
            if entry is None:
                continue
            weight = times * self.idf(term) ** 2
            for unit, count in zip(entry[0], entry[1]):
                total[unit] += weight * LOGS[count] / sizes[unit]
        return total


class Field:
    """One kind of term, indexed by whole documents and, if some are long, also by passages that
    repeat the title."""

    def __init__(
        self, texts: list[list[str]], titles: list[int], stride: int, split: bool, expand=None
    ) -> None:
        self.whole = View()
        for terms in texts:
            self.whole.add(expand(terms) if expand else terms)
        self.whole.finish()
        self.passages = self.whole
        self.owner = array("I", range(len(texts)))
        self.starts = array("I", [0]) * len(texts)
        if not split:
            return
        self.passages = View()
        self.owner = array("I")
        self.starts = array("I")
        for document, terms in enumerate(texts):
            size = len(terms)
            head = terms[: min(titles[document], HEAD)]
            starts = range(0, max(1, size - PASSAGE // 2), stride)
            for start in starts:
                # The last passage takes what is left
                chunk = terms[start:] if start == starts[-1] else terms[start : start + PASSAGE]
                if start:
                    chunk = head + chunk
                self.passages.add(expand(chunk) if expand else chunk)
                self.owner.append(document)
                self.starts.append(start)
        self.passages.finish()

    def finish_cosine(self) -> None:
        self.whole.finish_cosine()
        if self.passages is not self.whole:
            self.passages.finish_cosine()

    def best(self, scores: dict[int, float]) -> tuple[dict[int, float], dict[int, int]]:
        """The score of the best passage of each document, and where that passage starts."""
        owner, starts = self.owner, self.starts
        best: dict[int, float] = {}
        where: dict[int, int] = {}
        for unit, score in scores.items():
            document = owner[unit]
            if score > best.get(document, 0.0):
                best[document] = score
                where[document] = starts[unit]
        return best, where

    def judged(
        self, weights: dict[str, float], cosine: bool = False, related=None
    ) -> tuple[dict[int, float], dict[int, int]]:
        """Mean of the scores of the whole document and of its best passage, and where this starts."""

        def score(view: View) -> dict[int, float]:
            return view.cosine(weights) if cosine else view.scores(weights, related)

        whole = scaled(score(self.whole))
        if self.passages is self.whole:
            return whole, {}
        best, where = self.best(score(self.passages))
        local = scaled(best)
        return {d: 0.5 * s + 0.5 * local.get(d, 0.0) for d, s in whole.items()}, where


class Vocabulary:
    """Finds the stems of the collection that are written almost like another one."""

    def __init__(self, terms: list[str]) -> None:
        self.terms = terms
        self.having: dict[str, array] = {}  # piece -> stems that have it
        for i, term in enumerate(terms):
            for piece in self._split(term):
                entry = self.having.get(piece)
                if entry is None:
                    entry = self.having[piece] = array("I")
                entry.append(i)
        self.found: dict[str, list[tuple[str, float]]] = {}

    def _split(self, term: str) -> list[str]:
        """Pieces of a stem; only its beginning is marked, because its end is where it was cut."""
        marked = f"_{term}"
        return sorted({marked[i : i + PIECE] for i in range(max(1, len(marked) - PIECE + 1))})

    def _weight(self, piece: str) -> float:
        return math.log(1 + (len(self.terms) + 1) / (len(self.having.get(piece, ())) + 1))

    def related(self, term: str) -> list[tuple[str, float]]:
        """The stem itself, with 1.0, and the most similar ones, from SIMILAR to 1.0."""
        known = self.found.get(term)
        if known is not None:
            return known
        result = [(term, 1.0)]
        if not any(c.isdigit() for c in term):  # another number is another thing
            shared: defaultdict[int, float] = defaultdict(float)
            own = 0.0
            for piece in self._split(term):
                weight = self._weight(piece)
                own += weight
                for i in self.having.get(piece, ()):
                    shared[i] += weight
            close = []
            for i, common in shared.items():
                # The other stem weighs at least what they share, so most are discarded here
                if 2 * common < SIMILAR * (own + common):
                    continue
                other = self.terms[i]
                if other == term:
                    continue
                whole = sum(self._weight(p) for p in self._split(other))
                similarity = 2 * common / (own + whole)
                if similarity >= SIMILAR:
                    close.append((similarity, other))
            result += [(other, s) for s, other in heapq.nlargest(MAX_RELATED, close)]
        self.found[term] = result
        return result


class Associations:
    """Which stems the whole collection uses in the same short blocks of text as another one."""

    def __init__(self, tokens: list[list[str]]) -> None:
        self.names: list[str] = []
        self.numbers: dict[str, int] = {}
        self.blocks: list[array] = []  # the different stems of each block
        self.having: list[array] = []  # stem -> blocks that have it
        self.found: dict[str, list[tuple[str, float]]] = {}
        numbers, known, having = self.numbers, self.names, self.having
        for stems in tokens:
            size = len(stems)
            starts = list(range(0, max(1, size - BLOCK // 2), BLOCK))
            for i, start in enumerate(starts):
                end = starts[i + 1] if i + 1 < len(starts) else size
                block = len(self.blocks)
                members = array("I")
                for term in dict.fromkeys(stems[start:end]):
                    number = numbers.get(term)
                    if number is None:
                        number = numbers[term] = len(known)
                        known.append(term)
                        having.append(array("I"))
                    members.append(number)
                    having[number].append(block)
                self.blocks.append(members)

    def of(self, term: str) -> list[tuple[str, float]]:
        """The stems most associated with this one: the correlation between their blocks, with a
        discount for pairs that were seen together only a few times."""
        known = self.found.get(term)
        if known is not None:
            return known
        result: list[tuple[str, float]] = []
        number = self.numbers.get(term)
        if number is not None and len(self.having[number]) > 1:
            own = self.having[number]
            df = len(own)
            size = len(self.blocks)
            read = own
            if df > MAX_BLOCKS:
                step = df / MAX_BLOCKS
                read = [own[int(i * step)] for i in range(MAX_BLOCKS)]
            together: Counter[int] = Counter()
            for block in read:
                together.update(self.blocks[block])
            ratio = df / len(read)
            limit = max(2, size * COMMON)
            close = []
            for other, count in together.items():
                if count < 2 or other == number:
                    continue
                other_df = len(self.having[other])
                if other_df > limit:
                    continue
                extra = (count - 1) * ratio - df * other_df / size
                if extra > 0:
                    close.append((extra / (math.sqrt(df * other_df) + 2), self.names[other]))
            result = [(other, s) for s, other in heapq.nlargest(MAX_ASSOCIATES, close)]
        self.found[term] = result
        return result


def unit_vector(vector: list[float]) -> list[float] | None:
    size = math.sqrt(sum(map(mul, vector, vector)))
    return [v / size for v in vector] if size > 0 else None


def orthonormal(basis: list[list[float]]) -> list[list[float]]:
    """Gram-Schmidt; directions that add nothing new are dropped."""
    kept: list[list[float]] = []
    for vector in basis:
        before = math.sqrt(sum(map(mul, vector, vector)))
        if before <= 0:
            continue
        for other in kept:
            common = sum(map(mul, vector, other))
            vector = [a - common * b for a, b in zip(vector, other)]
        size = math.sqrt(sum(map(mul, vector, vector)))
        if size > 1e-6 * before:
            kept.append([a / size for a in vector])
    return kept


class Topics:
    """Latent semantic analysis: the main directions of the matrix of blocks and stems, found by
    subspace iteration over a sample of the blocks. Each stem has a vector, already times its idf."""

    def __init__(self, associations: Associations) -> None:
        self.vectors: dict[str, array] = {}
        blocks = associations.blocks
        step = max(1.0, sum(map(len, blocks)) / MAX_CELLS)
        sample = [blocks[int(i * step)] for i in range(int(len(blocks) / step))]
        size = len(sample)
        if size < BLOCKS_PER_TOPIC * LEAST_TOPICS:
            return
        seen: Counter[int] = Counter()
        for block in sample:
            seen.update(block)
        limit = max(2, size * COMMON)
        columns_of: dict[int, int] = {}
        kept: list[str] = []
        rarity: list[float] = []
        for number, count in seen.items():
            name = associations.names[number]
            if 2 <= count <= limit and len(name) > 2 and name not in LIGHT_STEMS:
                columns_of[number] = len(kept)
                kept.append(name)
                rarity.append(math.log(size / count))
        width = len(kept)
        if width < LEAST_TOPICS:
            return

        # Every cell is idf / size of the row, so the products only need sums of the right cells
        rows = []
        scales: list[float] = []
        members: list[list[int]] = [[] for _ in kept]
        cells = 0
        for block in sample:
            row = [columns_of[n] for n in block if n in columns_of]
            if not row:
                continue
            at = len(rows)
            for column in row:
                members[column].append(at)
            cells += len(row)
            scales.append(1.0 / math.sqrt(sum(rarity[c] ** 2 for c in row)))
            if len(row) < 2:
                row += [width, width]  # an extra cell that is always zero
            rows.append(itemgetter(*row))
        columns = [itemgetter(*places) for places in members]  # each one has two or more

        def forward(vector: list[float]) -> list[float]:
            values = list(map(mul, vector, rarity))
            values.append(0.0)
            return [scale * sum(get(values)) for get, scale in zip(rows, scales)]

        def backward(vector: list[float]) -> list[float]:
            values = list(map(mul, vector, scales))
            return [weight * sum(get(values)) for get, weight in zip(columns, rarity)]

        count = min(TOPICS, len(rows) // BLOCKS_PER_TOPIC, MAX_WORK // max(1, cells), width)
        if count < LEAST_TOPICS:
            return
        source = random.Random(0)
        basis = [[source.gauss(0.0, 1.0) for _ in range(width)] for _ in range(count)]
        for _ in range(TOPIC_ROUNDS):
            left = orthonormal([forward(vector) for vector in basis])
            basis = [backward(vector) for vector in left]
        basis = orthonormal(basis)
        if len(basis) < LEAST_TOPICS:
            return
        for name, weight, places in zip(kept, rarity, zip(*basis)):
            self.vectors[name] = array("d", [weight * p for p in places])

    def of_words(self, stems: set[str]) -> list[float] | None:
        """The direction of a text, from its different stems."""
        vectors = self.vectors
        parts = [vectors[t] for t in sorted(stems) if t in vectors]
        if not parts:
            return None
        return unit_vector([sum(values) for values in zip(*parts)])

    def of_query(self, weights: dict[str, float]) -> list[float] | None:
        parts = [
            [weight * v for v in self.vectors[term]]
            for term, weight in weights.items()
            if term in self.vectors
        ]
        if not parts:
            return None
        return unit_vector([sum(values) for values in zip(*parts)])


def closeness(first: list[int], second: list[int]) -> float:
    """Sum of 1/distance of the close occurrences of two words; the order of the query counts more."""
    forward, backward = 1.0, 0.6
    if len(first) > len(second):
        first, second = second, first
        forward, backward = backward, forward
    total = 0.0
    size = len(second)
    for position in first:
        at = bisect_left(second, position)
        best = 0.0
        if at < size:
            distance = second[at] - position
            if 0 < distance <= WINDOW:
                best = forward / distance
        if at > 0:
            distance = position - second[at - 1]
            if 0 < distance <= WINDOW:
                best = max(best, backward / distance)
        total += best
    return total


def best_span(present: dict[str, list[int]], value: dict[str, float], title: int) -> float:
    """Weight of the different query words in the short span that has most of them. Words of the
    title count for every span."""
    everywhere = 0.0
    spans: defaultdict[int, float] = defaultdict(float)
    for term, places in present.items():
        weight = value[term]
        if places[0] < title:
            everywhere += weight
            continue
        blocks = {place // HALF_SPAN for place in places}
        # Each span is a block and the next one, so a word is in the spans of its block and the previous
        for span in blocks | {block - 1 for block in blocks}:
            spans[span] += weight
    return everywhere + max(spans.values(), default=0.0)


def all_pieces(found: list[str]) -> list[str]:
    return [p for w in found for p in pieces(w)]


class Engine:
    def __init__(self, docs: list[tuple[str, str]]) -> None:
        self.titles: list[int] = []  # content words in each title
        texts: list[list[str]] = []
        for title, text in docs:
            head = words(title or "")
            self.titles.append(len(head))
            texts.append(head + words(text or ""))
        self.tokens = [[stem_term(w) for w in found] for found in texts]
        forms = [[fold(w) for w in found] for found in texts]

        split = any(len(found) > PASSAGE for found in texts)
        self.stems = Field(self.tokens, self.titles, PASSAGE // 2, split)
        self.stems.finish_cosine()
        self.exact = Field(forms, self.titles, PASSAGE // 2, split)
        # Pieces take more room, so their passages do not overlap
        split = split and sum(map(len, texts)) <= MAX_PIECE_TOKENS
        self.pieces = Field(texts, self.titles, PASSAGE, split, all_pieces)
        self.vocabulary = Vocabulary(list(self.stems.whole.postings))
        self.associations = Associations(self.tokens)
        self.topics = Topics(self.associations)
        # How much the contexts seen in this collection can teach, from 0.0 to 1.0
        seen = len(self.associations.blocks)
        self.learned = seen / (seen + HALF_LEARNED)
        self.positions: dict[int, dict[str, list[int]]] = {}
        self.profiles: dict[tuple[int, int], list[tuple[str, float]]] = {}
        self.directions: dict[tuple[int, int], list[float] | None] = {}

    def _positions(self, document: int) -> dict[str, list[int]]:
        found = self.positions.get(document)
        if found is None:
            found = {}
            for i, term in enumerate(self.tokens[document]):
                found.setdefault(term, []).append(i)
            self.positions[document] = found
        return found

    def _profile(self, document: int, start: int) -> list[tuple[str, float]]:
        """The heaviest stems of one passage of a document, as a vector of size 1."""
        key = (document, start)
        found = self.profiles.get(key)
        if found is None:
            view = self.stems.whole
            chunk = self.tokens[document][start : start + PASSAGE]
            heavy = heapq.nlargest(
                PROFILE,
                (
                    (LOGS[min(count, MAX_COUNT)] * view.idf(term), term)
                    for term, count in Counter(chunk).items()
                    if term not in LIGHT_STEMS
                ),
            )
            size = math.sqrt(sum(value * value for value, _ in heavy)) or 1.0
            found = self.profiles[key] = [(term, value / size) for value, term in heavy]
        return found

    def _direction(self, document: int, start: int) -> list[float] | None:
        """The topics of one passage of a document, with its title."""
        key = (document, start)
        if key not in self.directions:
            tokens = self.tokens[document]
            stems = set(tokens[start : start + PASSAGE])
            stems.update(tokens[: min(self.titles[document], HEAD)])
            self.directions[key] = self.topics.of_words(stems)
        return self.directions[key]

    def search(self, query: str) -> list[int]:
        named = names(query)
        stem_weights: defaultdict[str, float] = defaultdict(float)
        piece_weights: defaultdict[str, float] = defaultdict(float)
        exact_weights: defaultdict[str, float] = defaultdict(float)
        content: list[str] = []
        for word in words(query):
            plain = fold(word)
            stem = stem_term(word)
            if plain in LIGHT:
                weight = LIGHT_WEIGHT
            else:
                weight = NAME_WEIGHT if word in named else 1.0
                content.append(stem)
            stem_weights[stem] += weight
            exact_weights[plain] += weight
            for piece in pieces(word):
                piece_weights[piece] += weight

        stems = self.stems
        by_stem, where = stems.judged(stem_weights)
        related, _ = stems.judged(stem_weights, related=self.vocabulary.related)
        associated, trust = self._associated_scores(content, stem_weights)
        total: defaultdict[int, float] = defaultdict(float)
        for importance, scores in (
            (1.0, by_stem),
            (W_PIECES, self.pieces.judged(piece_weights)[0]),
            (W_EXACT, self.exact.judged(exact_weights)[0]),
            (W_RELATED, related),
            (W_COSINE, stems.judged(stem_weights, cosine=True)[0]),
            (W_ASSOCIATED * trust, associated),
        ):
            for document, score in scores.items():
                total[document] += importance * score
        if not total:
            return []

        candidates = heapq.nsmallest(RERANK, total, key=lambda d: (-total[d], d))
        self._add_structure(content, candidates, total)
        if trust:
            importance = W_CONTEXT * trust * self.learned
            self._add_context(content, stem_weights, candidates, where, importance, total)
        self._add_topics(content, stem_weights, candidates, where, total)
        self._add_feedback(stem_weights, candidates, where, total)
        self._add_votes(stem_weights, where, total)
        return heapq.nsmallest(100, total, key=lambda d: (-total[d], d))

    def _associated_scores(
        self, content: list[str], stem_weights: dict[str, float]
    ) -> tuple[dict[int, float], float]:
        """Scores for the words that the collection uses together with the words of the query, above
        all with several of them, and how much to trust these scores, from 0.0 to 1.0."""
        view = self.stems.whole
        idf = {t: view.idf(t) for t in dict.fromkeys(content) if view.df(t) > 1}
        known = sum(idf.values())
        if not known or len(self.tokens) < FEW:
            return {}, 0.0
        gathered: defaultdict[str, float] = defaultdict(float)
        support: Counter[str] = Counter()
        for stem, weight in idf.items():
            for other, strength in self.associations.of(stem):
                gathered[other] += weight * strength
                support[other] += 1
        chosen = heapq.nlargest(
            ASSOCIATED_TERMS,
            (
                (weight * math.sqrt(support[term] / len(idf)), term)
                for term, weight in gathered.items()
                if len(term) > 2
                and term not in stem_weights
                and term not in LIGHT_STEMS
                and view.df(term) > 1
            ),
        )
        if not chosen:
            return {}, 0.0
        strongest = chosen[0][0]
        expansion = {term: weight / strongest for weight, term in chosen}
        mean = strongest / known
        return self.stems.judged(expansion)[0], mean / (mean + HALF_TRUST)

    def _stand_ins(self, stem: str, wanted: set[str]) -> list[tuple[str, float]]:
        """Stems that can take the place of this one in a document that lacks it, best first, and how
        much of the word each one is worth. The other words of the query stand only for themselves."""
        strengths: dict[str, float] = {}
        for other, similarity in self.vocabulary.related(stem)[1:]:
            strengths[other] = similarity * similarity
        if len(self.tokens) >= FEW:
            for other, association in self.associations.of(stem)[:STAND_IN_ASSOCIATES]:
                if len(other) > 2:
                    strength = ASSOCIATE_STRENGTH * min(1.0, association)
                    strengths[other] = max(strengths.get(other, 0.0), strength)
        options = [
            (other, strength)
            for other, strength in strengths.items()
            if other not in wanted and other not in LIGHT_STEMS
        ]
        options.sort(key=lambda option: (-option[1], option[0]))
        return options

    def _add_structure(
        self, content: list[str], candidates: list[int], total: dict[int, float]
    ) -> None:
        """How close the query words are, how many of them are in one short span, and how early the
        document mentions them. A missing word is represented by its best stand-in."""
        view = self.stems.whole
        # Almost every long document has the common words, so passages tell better which are rare
        rare = self.stems.passages
        wanted = set(content)
        idf: dict[str, float] = {}
        stand_ins: dict[str, list[tuple[str, float]]] = {}
        for term in dict.fromkeys(content):
            options = self._stand_ins(term, wanted)
            if rare.df(term):
                idf[term] = rare.idf(term)
            elif options:  # a typo or an unseen form is as rare as the stem most similar to it
                idf[term] = rare.idf(options[0][0])
            else:
                continue
            stand_ins[term] = options
        known = sum(idf.values())
        if not known:
            return
        pairs: dict[tuple[str, str], float] = {}
        for gap, strength in ((1, 1.0), (2, 0.5)):
            for a, b in zip(content, content[gap:]):
                if a != b and a in idf and b in idf:
                    weight = strength * min(idf[a], idf[b])
                    pairs[a, b] = max(pairs.get((a, b), 0.0), weight)
        pair_total = sum(pairs.values())

        for document in candidates:
            positions = self._positions(document)
            present: dict[str, list[int]] = {}
            share: dict[str, float] = {}  # how much of each query word is really there
            used: set[str] = set()  # one stem does not stand for two words
            for term in idf:
                places = positions.get(term)
                if places is not None:
                    present[term] = places
                    share[term] = 1.0
                    continue
                for other, strength in stand_ins[term]:
                    if other in positions and other not in used:
                        used.add(other)
                        present[term] = positions[other]
                        share[term] = strength
                        break
            if not present:
                continue
            value = {t: idf[t] * share[t] for t in present}
            title = self.titles[document]
            # Texts open with their subject; every word of the title is at the opening
            early = sum(
                value[t] * LEAD / (LEAD + max(0, places[0] - title))
                for t, places in present.items()
            )
            bonus = (W_LEAD * early + W_SPAN * best_span(present, value, title)) / known
            if pair_total and len(present) > 1:
                norm = view.norms[document]
                near = 0.0
                for (a, b), weight in pairs.items():
                    if a in present and b in present:
                        amount = closeness(present[a], present[b])
                        near += weight * min(share[a], share[b]) * amount / (amount + norm)
                bonus += W_NEAR * near / pair_total
            total[document] += bonus

    def _add_context(
        self,
        content: list[str],
        stem_weights: dict[str, float],
        candidates: list[int],
        where: dict[int, int],
        importance: float,
        total: dict[int, float],
    ) -> None:
        """How many of the query words have, in the best passage, the company that they usually keep
        in this collection. Each word saturates by itself, so a passage about the whole question wins
        over one that is only about its most frequent subject."""
        view = self.stems.whole
        idf = {t: view.idf(t) for t in dict.fromkeys(content) if view.df(t) > 1}
        known = sum(idf.values())
        if not known:
            return
        chunks: list[set[str]] = []
        for document in candidates:
            start = where.get(document, 0)
            chunks.append(set(self.tokens[document][start : start + PASSAGE]))
        roots = [math.sqrt(len(chunk) + SHORT) for chunk in chunks]
        evidence = [0.0] * len(candidates)
        for term, weight in idf.items():
            company = [
                (other, strength)
                for other, strength in self.associations.of(term)
                if len(other) > 2 and other not in stem_weights and other not in LIGHT_STEMS
            ]
            if not company:
                continue
            amounts = [
                sum([strength for other, strength in company if other in chunk]) / root
                for chunk, root in zip(chunks, roots)
            ]
            some = [amount for amount in amounts if amount > 0]
            if not some:
                continue
            half = sum(some) / len(some)  # the usual amount is worth half
            for i, amount in enumerate(amounts):
                evidence[i] += weight * amount / (amount + half)
        for document, amount in zip(candidates, evidence):
            total[document] += importance * amount / known

    def _add_topics(
        self,
        content: list[str],
        stem_weights: dict[str, float],
        candidates: list[int],
        where: dict[int, int],
        total: dict[int, float],
    ) -> None:
        """How similar the topics of the query and of the best passage are. The first documents
        complete the topics of the query. It counts less when the topics do not know the rarest words
        of the query, and in small collections."""
        vectors = self.topics.vectors
        if not vectors or not content:
            return
        view = self.stems.whole
        weights = {term: stem_weights[term] for term in dict.fromkeys(content)}
        wanted = self.topics.of_query(weights)
        if wanted is None:
            return
        everything = sum(weight * view.idf(term) for term, weight in weights.items())
        covered = sum(weight * view.idf(term) for term, weight in weights.items() if term in vectors)
        if everything <= 0:
            return

        directions: dict[int, list[float]] = {}
        for document in candidates:
            direction = self._direction(document, where.get(document, 0))
            if direction is not None:
                directions[document] = direction
        if not directions:
            return
        first = heapq.nsmallest(TOPIC_DOCS, directions, key=lambda d: (-total[d], d))
        highest_total = total[first[0]] or 1.0
        gathered = [0.0] * len(wanted)
        for document in first:
            trust = (total[document] / highest_total) ** 2
            gathered = [g + trust * v for g, v in zip(gathered, directions[document])]
        centre = unit_vector(gathered)
        if centre is not None:
            mixed = [(1 - TOPIC_SHARE) * w + TOPIC_SHARE * c for w, c in zip(wanted, centre)]
            wanted = unit_vector(mixed) or wanted

        alike: list[tuple[int, float]] = []
        for document, direction in directions.items():
            similarity = sum(map(mul, wanted, direction))
            if similarity > 0:
                alike.append((document, similarity))
        if not alike:
            return
        highest = max(LEAST_ALIKE, max(similarity for _, similarity in alike))
        importance = W_TOPICS * self.learned * covered / everything / highest
        for document, similarity in alike:
            total[document] += importance * similarity

    def _add_feedback(
        self,
        stem_weights: dict[str, float],
        candidates: list[int],
        where: dict[int, int],
        total: dict[int, float],
    ) -> None:
        """The words that the first documents share bring related documents up a little."""
        size = len(self.tokens)
        if size < FEW:
            return
        view = self.stems.whole
        top = heapq.nsmallest(FEEDBACK_DOCS, candidates, key=lambda d: (-total[d], d))
        highest = total[top[0]] or 1.0
        gathered: defaultdict[str, float] = defaultdict(float)
        support: Counter[str] = Counter()
        for document in top:
            start = where.get(document, 0)
            chunk = self.tokens[document][start : start + PASSAGE]
            if not chunk:
                continue
            trust = (total[document] / highest) ** 2 / len(chunk)
            for term, count in Counter(chunk).items():
                gathered[term] += trust * count
                support[term] += 1
        limit = max(2, size * COMMON)
        chosen = heapq.nlargest(
            FEEDBACK_TERMS,
            (
                (weight * view.idf(term), term)
                for term, weight in gathered.items()
                if support[term] > 1
                and len(term) > 2
                and term not in stem_weights
                and view.df(term) <= limit
            ),
        )
        if not chosen:
            return
        strongest = chosen[0][0]
        expansion = {term: weight / strongest for weight, term in chosen}
        for document, score in self.stems.judged(expansion)[0].items():
            total[document] += W_FEEDBACK * score

    def _add_votes(
        self, stem_weights: dict[str, float], where: dict[int, int], total: dict[int, float]
    ) -> None:
        """Each of the first documents receives the votes of the ones most similar to it, and a vote
        is worth how good the voter is. The words of the query are left out of the comparison: every
        document here has them, so they would only repeat what the scores already say."""
        if len(self.tokens) < FEW:
            return
        pool = heapq.nsmallest(VOTERS, total, key=lambda d: (-total[d], d))
        if len(pool) < 3:
            return
        highest, lowest = total[pool[0]], total[pool[-1]]
        if highest <= lowest:
            return
        worth = [(total[d] - lowest) / (highest - lowest) for d in pool]

        having: defaultdict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, document in enumerate(pool):
            for term, value in self._profile(document, where.get(document, 0)):
                if term not in stem_weights:
                    having[term].append((i, value))
        alike: list[defaultdict[int, float]] = [defaultdict(float) for _ in pool]
        for entries in having.values():
            for at, (i, value) in enumerate(entries):
                row = alike[i]
                for j, other in entries[at + 1 :]:
                    row[j] += value * other
        for i in range(len(pool)):
            for j, similarity in list(alike[i].items()):
                if j > i:
                    alike[j][i] = similarity

        votes = []
        for row in alike:
            nearest = heapq.nlargest(NEIGHBOURS, ((s, j) for j, s in row.items()))
            weight = sum(s for s, _ in nearest)
            votes.append(sum(s * worth[j] for s, j in nearest) / (weight + HALF_VOTES))
        most = max(max(votes), LEAST_VOTES)
        for document, received in zip(pool, votes):
            total[document] += W_VOTES * received / most
