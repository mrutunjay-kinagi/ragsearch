r"""
Pattern matching for the agent toolkit's ``grep`` tool (#152).

The pattern comes from a model, and Python's ``re`` has no timeout: a backtracking pattern can run
for hours and cannot be interrupted from another thread. The defence is layered:

1. Literal matching is the default. The pattern is escaped, so matching is linear.
2. A pattern is at most ``MAX_PATTERN_CHARS`` characters long.
3. In regex mode the parsed pattern is checked before it is run. Rejected: backreferences; a
   quantifier or an alternation inside a repeated group, such as ``(a+)+`` or ``(a|ab)*``, the
   forms that backtrack exponentially; a repeat of something that can match nothing, such as
   ``(?:){9}``; a lookahead of unbounded length; and a pattern whose estimated work on one
   window is above ``REGEX_MAX_WORK``. The estimate is the window length, times the ways its
   quantifiers can match, times the pattern's length with fixed repeats such as ``{50}`` written
   out. It admits one open-ended quantifier with a long pattern, or two (``\w+@\w+``) with a
   short one. A pattern that matches the empty string, or that can only match at a position
   and never any text (``\b``), is rejected too.
4. In regex mode the text is scanned in windows of ``REGEX_WINDOW_CHARS`` characters, so the work
   of one uninterruptible ``re`` call is bounded whatever the length of the value. Windows overlap
   by ``REGEX_OVERLAP_CHARS``, so a match up to that long is always found; a longer one can be
   missed or cut short, and ``$`` is honoured only at the real end of the text.
5. In regex mode a deadline of ``REGEX_SECONDS`` is checked between windows.

With 3 and 4 the work for one window is polynomial and bounded: ``test_grep_regex_defence`` times
the slowest accepted shapes found in review on adversarial text. With 5 the whole scan ends at
most one window after the deadline. This is a bound on the damage, not a proof of linear time; a
caller that needs more can turn the tool off (``include_grep=False``).
"""

from __future__ import annotations

import re
from time import perf_counter
from typing import Any, Iterator, Optional, Tuple

try:  # Python 3.11+
    from re import _parser as _sre_parser
except ImportError:  # Python 3.10
    import sre_parse as _sre_parser

MAX_PATTERN_CHARS = 200
REGEX_WINDOW_CHARS = 400
REGEX_OVERLAP_CHARS = 200
# Each quantifier counts as at least this many ways to match: every one adds backtracking work.
_MIN_QUANTIFIER_COST = 2
# Limit of: window length x ways the quantifiers can match x written-out pattern length.
REGEX_MAX_WORK = 1_000_000_000
# Written-out length of a pattern (a{50} counts 50). Longer than a few windows can never match.
REGEX_MAX_EXPANDED_CHARS = 4 * REGEX_WINDOW_CHARS
# A lookahead may look at most this far, so that the window overlap always covers it.
REGEX_MAX_LOOKAHEAD_CHARS = 50
REGEX_SECONDS = 2.0
# A snippet is the match (its first SNIPPET_MATCH_CHARS characters) with this much text on each side.
SNIPPET_CONTEXT_CHARS = 60
SNIPPET_MATCH_CHARS = 120

_LITERAL_HINT = "Simplify the pattern, or set regex to false to search for the text literally."


class PatternError(ValueError):
    """A pattern that is refused, with a hint the model can act on."""

    def __init__(self, message: str, hint: str = _LITERAL_HINT):
        super().__init__(message)
        self.message = message
        self.hint = hint


def _subpatterns(value: Any) -> Iterator[Any]:
    """The parsed sub-patterns anywhere inside one parse-tree argument."""
    if isinstance(value, _sre_parser.SubPattern):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _subpatterns(item)


_TOO_COSTLY = (
    "The pattern could take very long: too many open-ended quantifiers for its length.",
    "Use one of *, + and {n,} (two only in a short pattern), and give the other quantifiers a small "
    "range, for example \\s{1,3} instead of \\s+. Or set regex to false to search for the text literally.",
)


def _measure(subpattern: Any, repeated: bool = False) -> Tuple[int, int]:
    """``(ways, size)`` of ``subpattern``.

    ``ways`` is an upper bound on the ways its quantifiers can match at one position; ``size`` is its
    length with fixed repeats written out, the work of one attempt. ``repeated`` is true inside a
    group that can repeat more than once. Raises ``PatternError`` for the constructs listed in the
    module docstring.
    """
    ways, size = 1, 0
    for op, argument in subpattern:
        name = str(op).rsplit(".", 1)[-1]
        if name.startswith("GROUPREF"):
            raise PatternError("Backreferences (such as \\1) are not supported.")
        if name.endswith("REPEAT"):
            low, high, body = argument
            if high > 1 and body.getwidth()[0] == 0:
                raise PatternError(
                    "A repeat of something that can match nothing, such as (a?){5} or (?:){9}, is not supported."
                )
            if low != high and repeated:
                raise PatternError(
                    "A quantifier inside a repeated group, such as (a+)+, is not supported: it can "
                    "take exponential time."
                )
            body_ways, body_size = _measure(body, repeated or high > 1)
            if low != high:
                span = min(high, REGEX_WINDOW_CHARS) - min(low, REGEX_WINDOW_CHARS) + 1
                ways *= max(span, _MIN_QUANTIFIER_COST)
            # The required copies are written out; the optional ones are counted in ``ways``.
            size += max(min(low, REGEX_MAX_EXPANDED_CHARS + 1), 1) * max(body_size, 1)
            ways *= body_ways
        elif name == "BRANCH":
            if repeated:
                raise PatternError(
                    "An alternation inside a repeated group, such as (a|ab)+, is not supported: it can "
                    "take exponential time."
                )
            measured = [_measure(branch, repeated) for branch in _subpatterns(argument)]
            ways *= max(sum(branch_ways for branch_ways, _ in measured), 1)
            size += sum(branch_size for _, branch_size in measured)
        elif name in ("ASSERT", "ASSERT_NOT"):
            direction, body = argument
            if direction > 0 and body.getwidth()[1] > REGEX_MAX_LOOKAHEAD_CHARS:
                raise PatternError(
                    f"A lookahead may cover at most {REGEX_MAX_LOOKAHEAD_CHARS} characters; (?=.*x) and "
                    "(?!.*x) are not supported.",
                    "Search for one part, then read the record, or use a bounded form such as (?=.{0,20}x).",
                )
            body_ways, body_size = _measure(body, repeated)
            ways *= body_ways
            size += max(body_size, 1)
        else:
            children = list(_subpatterns(argument))
            if not children:
                size += 1
            for child in children:
                child_ways, child_size = _measure(child, repeated)
                ways *= child_ways
                size += child_size
        if size > REGEX_MAX_EXPANDED_CHARS or REGEX_WINDOW_CHARS * ways * max(size, 1) > REGEX_MAX_WORK:
            raise PatternError(*_TOO_COSTLY)
    return ways, size


def _cost(subpattern: Any) -> int:
    """Estimated work of ``subpattern`` on one window; raises ``PatternError`` when it is refused."""
    ways, size = _measure(subpattern)
    work = REGEX_WINDOW_CHARS * ways * max(size, 1)
    if work > REGEX_MAX_WORK:
        raise PatternError(*_TOO_COSTLY)
    return work


def compile_pattern(pattern: str, regex: bool = False, ignore_case: bool = True) -> "re.Pattern[str]":
    """Compile ``pattern`` for ``first_match``. Raises ``PatternError`` for a pattern that is refused."""
    if len(pattern) > MAX_PATTERN_CHARS:
        raise PatternError(
            f"The pattern is {len(pattern)} characters long; the limit is {MAX_PATTERN_CHARS}.",
            "Search for a shorter, distinctive part of the text.",
        )
    flags = re.IGNORECASE if ignore_case else 0
    if not regex:
        return re.compile(re.escape(pattern), flags)
    try:
        parsed = _sre_parser.parse(pattern, flags)
        _cost(parsed)
        zero_width = parsed.getwidth()[1] == 0
        compiled = re.compile(pattern, flags)
    except PatternError:
        raise
    except (re.error, RecursionError, OverflowError) as exc:
        raise PatternError(
            f"Not a valid regular expression: {exc}.",
            "Escape special characters such as ( [ . * ? + with a backslash, or set regex to false to "
            "search for the text literally.",
        ) from exc
    except Exception as exc:  # an unexpected parse tree: refuse rather than run an unchecked pattern
        raise PatternError(f"The regular expression could not be checked ({type(exc).__name__}).") from exc
    if compiled.search(""):
        raise PatternError(
            "The pattern matches the empty string, so it would match every record.",
            "Require at least one character, for example + instead of *.",
        )
    if zero_width:
        raise PatternError(
            "The pattern matches a position but never any text, so it would find nothing.",
            "Add the text to look for, for example \\bclaim instead of \\b.",
        )
    return compiled


def first_match(
    compiled: "re.Pattern[str]", text: str, windowed: bool = False, deadline: Optional[float] = None
) -> Optional[Tuple[int, int, int]]:
    """Return ``(start, end, occurrences)`` for ``compiled`` in ``text``, or None when it is absent.

    ``start`` and ``end`` locate the first occurrence. ``windowed`` scans in overlapping windows
    (regex mode); ``deadline`` is a ``perf_counter()`` time after which ``PatternError`` is raised.
    """
    first: Optional[Tuple[int, int]] = None
    count = 0
    if not windowed or len(text) <= REGEX_WINDOW_CHARS:
        if deadline is not None and perf_counter() > deadline:
            raise _timeout()
        for match in compiled.finditer(text):
            if match.end() > match.start():
                first = first or match.span()
                count += 1
    else:
        step = REGEX_WINDOW_CHARS - REGEX_OVERLAP_CHARS
        end_anchored = "$" in compiled.pattern or "\\Z" in compiled.pattern
        position, covered = 0, 0  # covered: end of the last match counted
        while True:
            if deadline is not None and perf_counter() > deadline:
                raise _timeout()
            window_end = min(len(text), position + REGEX_WINDOW_CHARS)
            last = window_end == len(text)
            for match in compiled.finditer(text, max(position, covered), window_end):
                # A match that starts in the overlap belongs to the next window, which sees more of it.
                if end_anchored and not last and match.end() == window_end:
                    continue  # the window's edge, not the end of the text
                if match.end() > match.start() and (last or match.start() < position + step):
                    first = first or match.span()
                    count += 1
                    covered = match.end()
            if last:
                break
            position += step
    return None if first is None else (first[0], first[1], count)


def _timeout() -> PatternError:
    return PatternError(
        f"The regular expression took longer than {REGEX_SECONDS:g} seconds and was stopped.",
        "Simplify the pattern, limit the search with 'field', or set regex to false to search for "
        "the text literally.",
    )


def snippet(text: str, start: int, end: int) -> str:
    """The match with a little text on each side, on one line; '...' marks where text was left out."""
    shown_end = min(end, start + SNIPPET_MATCH_CHARS)
    left = max(0, start - SNIPPET_CONTEXT_CHARS)
    right = min(len(text), shown_end + SNIPPET_CONTEXT_CHARS)
    body = " ".join(text[left:right].split())
    return ("..." if left > 0 else "") + body + ("..." if right < len(text) else "")
