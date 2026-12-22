"""
Lexical (keyword) search: an in-memory BM25 index, and reciprocal rank fusion (#150).

Dense retrieval finds text with a similar meaning. It is unreliable for exact lookups: an identifier
such as ``CLM-1003``, a version string, a part number or a surname. BM25 ranks records by the query
terms they actually contain, so it covers that case. ``RagSearchEngine`` builds a ``BM25Index`` over
the text it indexes and uses it for ``mode="keyword"`` and ``mode="hybrid"``.

Pure Python, no dependencies. The index is rebuilt in memory each time an engine is built, unless
setup(cache_dir=...) restores it from the persistent index cache (ADR-0017).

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

import heapq
import math
import re
from bisect import bisect_left
from collections import Counter
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

SEARCH_MODES = ("semantic", "keyword", "hybrid")

# Rank constant of reciprocal rank fusion (Cormack, Clarke and Buettcher, 2009).
RRF_K = 60

# Hybrid search (#169): the share of the fused score that comes from the similarity; the rest comes
# from the keyword evidence. A record that holds an identifier from the query gets a bonus that puts
# it before every record that does not.
HYBRID_SEMANTIC_WEIGHT = 0.5
HYBRID_IDENTIFIER_BONUS = 1.0
# A query term that contains a digit and is found in at most max(IDENTIFIER_MAX_RECORDS,
# IDENTIFIER_MAX_SHARE of the records) is treated as an identifier: a record that contains it has
# full keyword evidence, however many other words the query holds.
IDENTIFIER_MAX_RECORDS = 3
IDENTIFIER_MAX_SHARE = 0.001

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
        # Most tokens hold no separator; splitting every one was a measurable
        # share of index build time on a 10,000-record table.
        if "." in token or "-" in token or "_" in token:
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
        # Postings hold (doc_id, tf_factor): the BM25 term-frequency factor
        # frequency * (k1 + 1) / (frequency + k1 * length_norm), which depends
        # only on the record, so it is computed once here instead of on every
        # search. A search then adds idf * tf_factor per posting.
        self._postings: Dict[str, List[Tuple[int, float]]] = {}
        self._lengths: List[int] = []
        per_record_counts = []
        for text in texts:
            counts = Counter(tokenize(text))
            per_record_counts.append(counts)
            self._lengths.append(sum(counts.values()))
        self.size = len(self._lengths)
        self._average_length = (sum(self._lengths) / self.size) if self.size else 0.0
        for doc_id, counts in enumerate(per_record_counts):
            norm = 1.0 - self.b
            if self._average_length:
                norm += self.b * self._lengths[doc_id] / self._average_length
            denominator_base = self.k1 * norm
            for term, frequency in counts.items():
                factor = frequency * (self.k1 + 1.0) / (frequency + denominator_base)
                self._postings.setdefault(term, []).append((doc_id, factor))

    def __len__(self) -> int:
        return self.size

    def to_state(self) -> Dict[str, Any]:
        """The index as plain JSON values, for the persistent index cache (ADR-0017).

        Postings, record lengths and the ranking settings: everything search
        needs, so a restored index ranks exactly as this one does without
        tokenizing the records again.
        """
        return {
            "k1": self.k1,
            "b": self.b,
            "max_df_ratio": self.max_df_ratio,
            "stopwords": sorted(self.stopwords),
            "lengths": list(self._lengths),
            # Parallel lists per term, not [doc_id, tf_factor] pairs: smaller
            # JSON, and restoring validates with C-speed min/max instead of a
            # Python check per posting.
            "postings": {
                term: [
                    [doc_id for doc_id, _ in postings],
                    [factor for _, factor in postings],
                ]
                for term, postings in self._postings.items()
            },
        }

    @classmethod
    def from_state(cls, state: object) -> "BM25Index":
        """Restore an index written by ``to_state()``; raise ValueError on a malformed state."""
        if not isinstance(state, dict):
            raise ValueError("the keyword index state is not an object")
        lengths = state.get("lengths")
        postings = state.get("postings")
        stopwords = state.get("stopwords")
        if (
            not isinstance(lengths, list)
            or not all(isinstance(length, int) and not isinstance(length, bool) and length >= 0 for length in lengths)
            or not isinstance(postings, dict)
            or not isinstance(stopwords, list)
            or not all(isinstance(word, str) for word in stopwords)
        ):
            raise ValueError("the keyword index state has an unexpected shape")
        restored_postings: Dict[str, List[Tuple[int, float]]] = {}
        for term, entries in postings.items():
            if (
                not isinstance(term, str)
                or not isinstance(entries, list)
                or len(entries) != 2
                or not isinstance(entries[0], list)
                or not isinstance(entries[1], list)
                or not entries[0]
                or len(entries[0]) != len(entries[1])
            ):
                raise ValueError("the keyword index state has a malformed posting list")
            doc_ids, factors = entries
            # Factors are the precomputed BM25 term-frequency factors
            # (floats since the performance pass); older integer
            # frequencies are not a valid state for this format version.
            valid = (
                set(map(type, doc_ids)) == {int}
                and set(map(type, factors)) <= {int, float}
                and min(doc_ids) >= 0
                and max(doc_ids) < len(lengths)
                and min(factors) > 0
            )
            if not valid:
                raise ValueError("the keyword index state has a malformed posting")
            restored_postings[term] = [(doc_id, float(factor)) for doc_id, factor in zip(doc_ids, factors)]
        # Built empty, then filled: the constructor tokenizes, which is the
        # work restoring exists to skip. Its validation still runs.
        index = cls(
            [],
            k1=state.get("k1", 1.5),
            b=state.get("b", 0.75),
            max_df_ratio=state.get("max_df_ratio", 0.5),
            stopwords=stopwords,
        )
        index._postings = restored_postings
        index._lengths = list(lengths)
        index.size = len(lengths)
        index._average_length = (sum(lengths) / index.size) if index.size else 0.0
        return index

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
            idf = self._idf(len(postings))
            for doc_id, factor in postings:
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * factor
        if top_k < len(scores):
            # A common term matches thousands of records and top_k is small:
            # selecting the best few beats sorting every match. The negated
            # score keeps equal scores ordered by document id, as sorted did.
            return [
                (doc_id, -negated)
                for negated, doc_id in heapq.nsmallest(
                    top_k, ((-score, doc_id) for doc_id, score in scores.items())
                )
            ]
        return sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]

    @staticmethod
    def _wanted_in_postings(postings: List[Tuple[int, float]], wanted: Set[int]) -> List[int]:
        """The wanted doc ids present in ``postings`` (which are in doc-id order).

        Hybrid search asks about a handful of candidates, while a common
        term's postings run to thousands of records: probing each wanted id
        with a binary search beats scanning the whole list. When the wanted
        set is the larger side, scanning is cheaper, so both paths stay.
        """
        if len(postings) > 4 * len(wanted):
            found = []
            for doc_id in wanted:
                position = bisect_left(postings, doc_id, key=lambda posting: posting[0])
                if position < len(postings) and postings[position][0] == doc_id:
                    found.append(doc_id)
            return found
        return [doc_id for doc_id, _ in postings if doc_id in wanted]

    def _idf(self, frequency: int) -> float:
        return math.log(1.0 + (self.size - frequency + 0.5) / (frequency + 0.5))

    def query_evidence(self, query: object, doc_ids: Iterable[int]) -> Dict[int, float]:
        """How strongly each of ``doc_ids`` matches ``query`` by its words, from 0 to 1.

        The value is the share of the query that the record contains: the summed IDF of the query's
        terms found in the record, divided by the summed IDF of all the query's terms. A term that
        is in no record counts in the total with the IDF of an unseen term, so a record that shares
        one everyday word with a question about something else scores low. Function words and terms
        found in too many records are left out, as in ``search()``.

        A record that contains an identifier from the query scores 1.0 (see ``identifier_matches``).
        So ``What is the status of CLM-1003?`` gives the record ``CLM-1003`` full evidence.

        Unlike a BM25 score, the value is comparable between queries. Hybrid search uses it to
        weigh the keyword ranking.
        """
        wanted = set(int(doc_id) for doc_id in doc_ids)
        evidence = {doc_id: 0.0 for doc_id in wanted}
        if not wanted or not self.size:
            return evidence
        total = 0.0
        for term in self._evidence_terms(query):
            weight = self._idf(self.document_frequency(term))
            total += weight
            for doc_id in self._wanted_in_postings(self._postings.get(term, []), wanted):
                evidence[doc_id] += weight
        identified = self.identifier_matches(query, wanted)
        for doc_id in evidence:
            evidence[doc_id] = 1.0 if doc_id in identified else (min(evidence[doc_id] / total, 1.0) if total else 0.0)
        return evidence

    def identifier_matches(self, query: object, doc_ids: Iterable[int]) -> Set[int]:
        """The subset of ``doc_ids`` that contain an identifier from ``query``.

        An identifier is a query term that holds a digit and is found in at most
        ``max(IDENTIFIER_MAX_RECORDS, IDENTIFIER_MAX_SHARE * records)`` records: ``CLM-1003``,
        ``4.2.1``, an order number. A year that is in many records is not one.
        """
        wanted = set(int(doc_id) for doc_id in doc_ids)
        found: Set[int] = set()
        if not wanted or not self.size:
            return found
        limit = max(IDENTIFIER_MAX_RECORDS, int(self.size * IDENTIFIER_MAX_SHARE))
        for term in self._evidence_terms(query):
            postings = self._postings.get(term, ())
            if 0 < len(postings) <= limit and any(character.isdigit() for character in term):
                found.update(self._wanted_in_postings(list(postings), wanted))
        return found

    def _evidence_terms(self, query: object) -> List[str]:
        """The query's distinct content terms, including those that are in no record, without the too-common ones."""
        tokens = list(dict.fromkeys(tokenize(query)))
        content = [term for term in tokens if term not in self.stopwords] or tokens
        if self.max_df_ratio is None or self.size < 3:
            return content
        return [term for term in content if self.document_frequency(term) <= self.size * self.max_df_ratio]

    def matching(self, query: object, doc_ids: Iterable[int], include_common: bool = False) -> Set[int]:
        """The subset of ``doc_ids`` that contain at least one of the query's matching terms.

        With ``include_common``, also the terms that ranking ignores for being in too many records.
        """
        wanted = set(int(doc_id) for doc_id in doc_ids)
        found: Set[int] = set()
        if not wanted:
            return found
        for term in self.query_terms(query, include_common):
            found.update(self._wanted_in_postings(self._postings[term], wanted))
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


def evidence_weighted_fusion(
    keyword: Sequence[int],
    semantic: Sequence[Tuple[int, float]],
    evidence: Mapping[int, float],
    identified: Iterable[int] = (),
    semantic_weight: float = HYBRID_SEMANTIC_WEIGHT,
) -> List[Tuple[int, float]]:
    """Fuse keyword hits and a semantic ranking into ``(doc_id, score)``, best first (#169).

    ``score = semantic_weight * similarity + (1 - semantic_weight) * evidence``, where

    - ``similarity`` is the record's similarity rescaled over the semantic candidates, so the best
      is 1 and the last is 0 (a record that is not a semantic candidate has 0). Rescaling makes the
      score independent of the range an embedding model uses;
    - ``evidence`` (0 to 1, see ``BM25Index.query_evidence``) is how much of the query the record
      contains (a record that is not a keyword hit has 0).

    A record in ``identified`` (it holds an identifier from the query) also gets
    ``HYBRID_IDENTIFIER_BONUS``, which puts it before every record that is not. Scores above 1 mean
    exactly that.

    Reciprocal rank fusion, used before, gave a record a full share for each ranking it was in,
    whatever its similarity and however little of the query it contained: a record that shared one
    everyday word with a question outranked the record that answered it in other words.

    ``keyword`` is document ids and ``semantic`` ``(doc_id, similarity)`` pairs, both best first. On
    equal scores a keyword hit comes first, then the earlier rank.
    """
    if not 0.0 <= semantic_weight <= 1.0:
        raise ValueError("semantic_weight must be between 0 and 1")
    pinned = set(identified)
    scores: Dict[int, float] = {}
    for doc_id in keyword:
        scores[doc_id] = (1.0 - semantic_weight) * float(evidence.get(doc_id, 0.0))
        if doc_id in pinned:
            scores[doc_id] += HYBRID_IDENTIFIER_BONUS
    if semantic:
        high = max(float(similarity) for _, similarity in semantic)
        low = min(float(similarity) for _, similarity in semantic)
        span = high - low
        for doc_id, similarity in semantic:
            rescaled = (float(similarity) - low) / span if span > 0 else 1.0
            scores[doc_id] = scores.get(doc_id, 0.0) + semantic_weight * rescaled
    order = {doc_id: position for position, doc_id in enumerate(scores)}
    return sorted(scores.items(), key=lambda item: (-item[1], order[item[0]]))
