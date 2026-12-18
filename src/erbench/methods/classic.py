"""Non-learned and lightly learned baselines that run on a laptop in seconds."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from erbench.blocking import Candidates
from erbench.data import Dataset
from erbench.features import features
from erbench.methods.base import Method


def pair_features(ds: Dataset, cand: Candidates) -> pd.DataFrame:
    # Recomputed per method on purpose, so each method's time includes its own features.
    return features(ds, cand.i, cand.j)


class Exact(Method):
    name = "exact"
    description = "Match when every key field is non-empty and identical after cleaning."
    fixed_threshold = 1.0

    def score(self, ds, cand, dev, labels):
        ok = np.ones(len(cand), dtype=bool)
        for f in ds.exact_fields:
            v = ds.records[f].to_numpy(dtype=object)
            left, right = v[cand.i], v[cand.j]
            ok &= (left == right) & (left != "")
        return ok.astype(np.float32)


class Rules(Method):
    name = "rules"
    description = (
        "Average of per-field similarities (Jaro-Winkler, token sort, edit distance, exact), "
        "skipping fields missing on either side."
    )

    def score(self, ds, cand, dev, labels):
        feats = pair_features(ds, cand).to_numpy()
        with np.errstate(invalid="ignore"):
            out = np.nanmean(feats, axis=1)
        return np.nan_to_num(out, nan=0.0)


class TfIdf(Method):
    name = "tfidf"
    description = "Cosine similarity of character 3-gram TF-IDF vectors of the whole record."

    def score(self, ds, cand, dev, labels):
        text = ds.records[ds.field_names()].agg(" ".join, axis=1).str.strip()
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 3), min_df=1, dtype=np.float32)
        x = vec.fit_transform(text)  # rows are L2-normalized
        out = np.empty(len(cand), dtype=np.float32)
        step = 500_000
        for s in range(0, len(cand), step):
            a = x[cand.i[s : s + step]]
            b = x[cand.j[s : s + step]]
            out[s : s + step] = np.asarray(a.multiply(b).sum(axis=1)).ravel()
        return out


class LogReg(Method):
    name = "logreg"
    description = (
        "Logistic regression on the per-field similarities plus missing-value flags, "
        "trained on labelled dev-split candidate pairs."
    )
    supervised = True

    def score(self, ds, cand, dev, labels):
        feats = pair_features(ds, cand)
        x = np.hstack([feats.fillna(0.0).to_numpy(), feats.isna().to_numpy(dtype=np.float32)])
        y = labels[dev]
        if y.min() == y.max():
            raise ValueError("dev split has only one class; cannot train")
        model = LogisticRegression(max_iter=1000, class_weight="balanced")
        model.fit(x[dev], y)
        return model.predict_proba(x)[:, 1].astype(np.float32)
