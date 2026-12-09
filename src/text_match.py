"""Forgiving keyword matching for the agent's calendar, note and document search.

Case, accents and punctuation never matter, in any script. A query matches a
text when each of its words starts a word of the text, ignoring plural
endings (so "reunion" finds "Reuniones" and "party" finds "parties"), or when the query, run together,
appears in the text run together (so "cluster tic" finds "ClústerTIC").
"""

import re
import unicodedata

_SEPARATORS = re.compile(r"[\W_]+")
# The combining accent blocks that NFKD splits off letters ("é" -> "e" + "´").
# A regex keeps folding fast on long documents.
_ACCENTS = re.compile("[\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff\ufe20-\ufe2f]+")


def fold_text(text) -> str:
    """Lowercase ``text`` without accents, with punctuation turned into spaces."""
    text = str(text or "")
    if not text.isascii():
        text = _ACCENTS.sub("", unicodedata.normalize("NFKD", text))
    return _SEPARATORS.sub(" ", text.casefold()).strip()


def _stem(word: str) -> str:
    """A word without a plural ending: "reuniones" -> "reunion", "parties" -> "party"."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    for ending in ("es", "s"):
        if len(word) > len(ending) + 3 and word.endswith(ending) and not word.endswith("ss"):
            return word[: -len(ending)]
    return word


def _term_matches(word: str, term: str) -> bool:
    stem = _stem(term)
    return word.startswith(stem) or _stem(word) == stem


def keywords_match(text, query) -> bool:
    """Whether every word of ``query`` is found in ``text`` (see module doc)."""
    wanted = fold_text(query).split()
    if not wanted:
        return False
    folded = fold_text(text)
    if "".join(wanted) in folded.replace(" ", ""):
        return True
    words = folded.split()
    return all(any(_term_matches(word, term) for word in words) for term in wanted)
