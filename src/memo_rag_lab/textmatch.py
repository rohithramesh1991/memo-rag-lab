"""Text normalisation for matching evidence quotes against parsed text and chunks."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_FOLD = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        "−": "-",
        " ": " ",
    }
)
_MD = re.compile(r"[*#_`|]")


def ws(s: str) -> str:
    """Collapse whitespace."""
    return _WS.sub(" ", s).strip()


def loose(s: str) -> str:
    """Fold quotes, dashes, case and markdown symbols, and drop all whitespace."""
    s = unicodedata.normalize("NFKC", s).translate(_FOLD).lower()
    return _WS.sub("", _MD.sub("", s))


def quote_in(quote: str, text: str) -> bool:
    """Is the quote in the text, allowing for a chunk boundary that splits it in two?"""
    q, t = loose(quote), loose(text)
    if not q:
        return False
    if q in t:
        return True
    half = len(q) // 2
    return len(q) >= 40 and (q[:half] in t or q[half:] in t)
