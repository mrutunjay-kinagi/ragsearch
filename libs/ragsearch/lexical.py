"""
Lexical (keyword) search: an in-memory BM25 index, and reciprocal rank fusion (#150).

Dense retrieval finds text with a similar meaning. It is unreliable for exact lookups: an identifier
such as ``CLM-1003``, a version string, a part number or a surname. BM25 ranks records by the query
terms they actually contain, so it covers that case. ``RagSearchEngine`` builds a ``BM25Index`` over
the text it indexes and uses it for ``mode="keyword"`` and ``mode="hybrid"``.

Pure Python, no dependencies. The index is rebuilt in memory each time an engine is built; it is not
written to disk.

Tokenizer rules (``tokenize``):

- Text is lower-cased. There is no stemming, and every word is indexed, so the index works the
  same for every language that separates words with spaces or punctuation.
- A token is a run of letters, digits and ``_``. Runs joined by a single ``.`` or ``-`` stay
  together, so ``CLM-1003``, ``v0.2.0``, ``a_b`` and ``3.5`` are each one token.
- A joined token is also indexed as its parts: ``CLM-1003`` gives ``clm-1003``, ``clm`` and
  ``1003``. This is deliberate. A query for ``1003`` or for ``water`` then finds ``CLM-1003`` and
  ``water-damage``. The cost is that ``1003`` also finds ``INV-1003``; the full identifier still
  ranks first, because it matches on the whole token as well as on the parts.
- Matching is on whole tokens. ``CLM-10`` does not find ``CLM-1003`` and ``claim`` does not find
  ``claims``.
- Other separators split: ``INV/2024/07`` and ``12:30`` become separate tokens.

Common terms: a query term found in more than half of the records is ignored (``max_df_ratio``),
when the index holds at least three records. Such a term cannot tell records apart; in the classic
BM25 formula its weight is zero or negative. This is what keeps the ``clm`` of a table where every
row has a ``CLM-`` id from making every record a keyword match.

Function words: a query term in ``QUERY_STOPWORDS`` (``the``, ``in``, ``of``, ``was`` and other
English function words) is ignored as well. The rule above does not catch them in a small corpus:
in a table of eight rows ``the`` was in four and ``in`` in two, so a question with no connection to
the data ("zebra migration patterns in the Serengeti") counted as a keyword match. The list applies
to queries only; the index holds every word, and a query made of nothing but such words is
searched as written (``or`` alone still finds the state code). Words that are also common codes
(``us``, ``it``, ``no``, ``me``) are not on the list. For another language pass ``stopwords=...``
to ``BM25Index``, or ``frozenset()`` to switch the list off.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

SEARCH_MODES = ("semantic", "keyword", "hybrid")

# Rank constant of reciprocal rank fusion (Cormack, Clarke and Buettcher, 2009).
RRF_K = 60

# English function words ignored in queries. Kept short on purpose: words that carry no topic.
QUERY_STOPWORDS = frozenset(
    """
    a an and any are as at be been but by can could did do does for from had has have how if in into
    is its of on or so than that the their them then there these they this those to
    was we were what when where which who whom whose why will with would you your
    """.split()
)

_TOKEN = re.compile(r"\w+(?:[.\-]\w+)*")
_PART_SEPARATOR = re.compile(r"[._\-]+")


def tokenize(text: object) -> List[str]:
    """Split ``text`` into lower-case tokens. See the module docstring for the rules."""
    tokens: List[str] = []
    for token in _TOKEN.findall(str(text).lower()):
        tokens.append(token)
        parts = [part for part in _PART_SEPARATOR.split(token) if part]
        if len(parts) > 1:
            tokens.extend(parts)
    return tokens


def validate_search_mode(mode: object) -> str:
    """Return ``mode`` if it is one of ``SEARCH_MODES``; raise ``ValueError`` otherwise."""
    if not isinstance(mode, str) or mode not in SEARCH_MODES:
        raise ValueError(f"search mode must be one of {', '.join(SEARCH_MODES)}; got {mode!r}")
    return mode


class BM25Index:
    """Okapi BM25 over a list of texts. Document ids are the positions of the texts.

    Args:
        texts: One string per record, in index order.
        k1: Term-frequency saturation (default 1.5).
        b: Length normalisation, 0 to 1 (default 0.75).
        max_df_ratio: A query term found in more than this share of the records is ignored, when
            the index has at least three records. ``None`` keeps every term.
        stopwords: Lower-case query terms to ignore (default ``QUERY_STOPWORDS``, English function
            words), unless the query holds nothing else. ``frozenset()`` keeps every term.

    The IDF is ``ln(1 + (N - df + 0.5) / (df + 0.5))``, which is never negative. Scores are not
    bounded and are comparable only within one query.
    """

    def __init__(
        self,
        texts: Iterable[object],
        k1: float = 1.5,
        b: float = 0.75,
        max_df_ratio: Optional[float] = 0.5,
        stopwords: Optional[Iterable[str]] = None,
    ):
        if k1 < 0:
            raise ValueError("k1 must be >= 0")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1")
        if max_df_ratio is not None and not 0.0 < max_df_ratio <= 1.0:
            raise ValueError("max_df_ratio must be in (0, 1] or None")
        self.k1 = float(k1)
        self.b = float(b)
        self.max_df_ratio = max_df_ratio
        self.stopwords = QUERY_STOPWORDS if stopwords is None else frozenset(str(word).lower() for word in stopwords)
        self._postings: Dict[str, List[Tuple[int, int]]] = {}
        self._lengths: List[int] = []
        for doc_id, text in enumerate(texts):
            counts = Counter(tokenize(text))
            self._lengths.append(sum(counts.values()))
            for term, frequency in counts.items():
                self._postings.setdefault(term, []).append((doc_id, frequency))
        self.size = len(self._lengths)
        self._average_length = (sum(self._lengths) / self.size) if self.size else 0.0

    def __len__(self) -> int:
        return self.size

    def document_frequency(self, term: str) -> int:
        """How many records contain ``term`` (an already lower-cased token)."""
        return len(self._postings.get(term, ()))

    def query_terms(self, query: object, include_common: bool = False) -> List[str]:
        """The distinct tokens of ``query`` that are used for matching: in the index and not too common.

        ``include_common`` keeps the terms that ranking ignores for being in too many records.
        """
        terms = []
        tokens = list(dict.fromkeys(tokenize(query)))
        if not include_common:
            content = [term for term in tokens if term not in self.stopwords]
            tokens = content or tokens  # a query of function words only is searched as written
        for term in tokens:
            frequency = self.document_frequency(term)
            if frequency == 0:
                continue
            if (
                not include_common
                and self.max_df_ratio is not None
                and self.size >= 3
                and frequency > self.size * self.max_df_ratio
            ):
                continue
            terms.append(term)
        return terms

    def search(self, query: object, top_k: int = 5) -> List[Tuple[int, float]]:
        """The ``top_k`` records that contain a query term, as ``(doc_id, score)``, best first.

        A record with no query term is never returned, so the list can be shorter than ``top_k`` or
        empty. Equal scores are ordered by document id.
        """
        if top_k <= 0:
            return []
        scores: Dict[int, float] = {}
        for term in self.query_terms(query):
            postings = self._postings[term]
            idf = math.log(1.0 + (self.size - len(postings) + 0.5) / (len(postings) + 0.5))
            for doc_id, frequency in postings:
                norm = 1.0 - self.b
                if self._average_length:
                    norm += self.b * self._lengths[doc_id] / self._average_length
                gain = idf * frequency * (self.k1 + 1.0) / (frequency + self.k1 * norm)
                scores[doc_id] = scores.get(doc_id, 0.0) + gain
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
        return ranked[:top_k]

    def matching(self, query: object, doc_ids: Iterable[int], include_common: bool = False) -> Set[int]:
        """The subset of ``doc_ids`` that contain at least one of the query's matching terms.

        With ``include_common``, also the terms that ranking ignores for being in too many records.
        """
        wanted = set(int(doc_id) for doc_id in doc_ids)
        found: Set[int] = set()
        if not wanted:
            return found
        for term in self.query_terms(query, include_common):
            found.update(doc_id for doc_id, _ in self._postings[term] if doc_id in wanted)
            if len(found) == len(wanted):
                break
        return found


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = RRF_K) -> List[Tuple[int, float]]:
    """Fuse ranked lists of document ids into one list of ``(doc_id, score)``, best first.

    Each list adds ``1 / (k + rank)`` to a document's score, with rank starting at 1. Only ranks are
    used, so lists whose scores are on different scales (cosine similarity and BM25) can be combined.
    Equal scores keep the order of the first appearance: earlier lists first, then rank.
    """
    if k < 0:
        raise ValueError("k must be >= 0")
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    order = {doc_id: position for position, doc_id in enumerate(scores)}
    return sorted(scores.items(), key=lambda item: (-item[1], order[item[0]]))
