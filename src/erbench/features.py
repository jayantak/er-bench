"""Per-field similarity features for candidate pairs.

Each field kind has one similarity in [0, 1]:

* ``name``: Jaro-Winkler
* ``text``: token-sort ratio (word order ignored)
* ``code``: exact match
* ``date``: normalized Levenshtein on the ``YYYYMMDD`` string (one wrong digit = 0.875)
* ``year``: 1 if equal, 0.5 if one apart, else 0

A missing value on either side gives NaN, so callers can tell "different" from "unknown".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler, Levenshtein

from erbench.data import Dataset, Field

CHUNK = 2_000_000


def _cpdist(left: list[str], right: list[str], scorer, scale: float = 1.0) -> np.ndarray:
    out = np.empty(len(left), dtype=np.float32)
    for s in range(0, len(left), CHUNK):
        out[s : s + CHUNK] = (
            process.cpdist(left[s : s + CHUNK], right[s : s + CHUNK], scorer=scorer, workers=-1)
            / scale
        )
    return out


def field_similarity(field: Field, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    lv = left.astype(str).tolist()
    rv = right.astype(str).tolist()
    if field.kind == "name":
        sim = _cpdist(lv, rv, JaroWinkler.normalized_similarity)
    elif field.kind == "text":
        sim = _cpdist(lv, rv, fuzz.token_sort_ratio, 100.0)
    elif field.kind == "date":
        sim = _cpdist(lv, rv, Levenshtein.normalized_similarity)
    elif field.kind == "code":
        sim = (left == right).astype(np.float32)
    elif field.kind == "year":
        ly = pd.to_numeric(pd.Series(left), errors="coerce").to_numpy()
        ry = pd.to_numeric(pd.Series(right), errors="coerce").to_numpy()
        diff = np.abs(ly - ry)
        sim = np.where(diff == 0, 1.0, np.where(diff == 1, 0.5, 0.0)).astype(np.float32)
    else:  # pragma: no cover - guarded by the Field type
        raise ValueError(field.kind)
    missing = (left == "") | (right == "")
    sim[missing] = np.nan
    return sim


def features(ds: Dataset, i: np.ndarray, j: np.ndarray) -> pd.DataFrame:
    """One column of similarities per field, one row per candidate pair."""
    cols = {}
    for f in ds.fields:
        values = ds.records[f.name].to_numpy(dtype=object)
        cols[f.name] = field_similarity(f, values[i], values[j])
    return pd.DataFrame(cols)
