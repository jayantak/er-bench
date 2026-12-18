"""Text normalization shared by datasets and methods."""

from __future__ import annotations

import re
import unicodedata

import jellyfish
import pandas as pd

_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")
_SPACES = re.compile(r"\s+")


def clean(value: object) -> str:
    """Lower-case, strip accents and punctuation, collapse spaces. Missing -> ''."""
    if value is None or (isinstance(value, float) and value != value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    text = _NON_ALNUM.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def clean_series(series: pd.Series) -> pd.Series:
    return series.map(clean)


def soundex(value: str) -> str:
    """Soundex of the first token, '' for empty input."""
    token = value.split(" ", 1)[0] if value else ""
    return jellyfish.soundex(token) if token else ""


def first_token(value: str) -> str:
    return value.split(" ", 1)[0] if value else ""
