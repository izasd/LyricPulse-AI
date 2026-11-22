"""Bring submitted lyrics closer to the text format used to train the models."""

from __future__ import annotations

import re
import unicodedata


_NON_WORD_RE = re.compile(r"[^\w\s]|_")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_lyrics(text: str) -> str:
    """Remove diacritics and punctuation, keeping words, digits and letter case.

    The UFMG source provides only its "Letra Tratada" column: lyrics without punctuation
    and, in practice, without diacritics ("nao", "voce", "coracao"). Lyrics pasted in the
    interface usually keep both, which would turn frequent words into out-of-vocabulary
    terms. This function changes only the input format; it does not alter any model.
    """
    decomposed = unicodedata.normalize("NFKD", text)
    without_marks = "".join(char for char in decomposed if not unicodedata.combining(char))
    without_punctuation = _NON_WORD_RE.sub(" ", without_marks)
    return _WHITESPACE_RE.sub(" ", without_punctuation).strip()
