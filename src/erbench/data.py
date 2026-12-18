"""The dataset contract every benchmark dataset follows.

A dataset is one table of records. Each record has:

* ``source``: which input it came from (``"a"``/``"b"`` for linkage, ``"a"`` for dedup),
* ``entity``: the ground-truth identity. Two records match exactly when their entities
  are equal. Matchers never see this column.
* the comparable fields listed in :attr:`Dataset.fields`, already cleaned to strings
  (``""`` means missing),
* blocking keys (columns starting with ``blk_``), derived from the fields.

Records are sorted so every source ``"a"`` record comes before every source ``"b"``
record. Pairs are stored as two aligned integer arrays ``(i, j)`` with ``i < j``, so in a
linkage task ``i`` is always the source-a record.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

FieldKind = Literal["name", "text", "code", "date", "year"]
Task = Literal["link", "dedup"]


@dataclass(frozen=True)
class Field:
    name: str
    kind: FieldKind


@dataclass
class Dataset:
    name: str
    task: Task
    records: pd.DataFrame
    fields: list[Field]
    blocking_keys: list[str]
    description: str
    source: str
    license: str
    # Fields that must all be equal (and non-empty) for the exact-match baseline.
    exact_fields: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        recs = self.records
        if self.task == "link":
            order = np.argsort(recs["source"].to_numpy() != "a", kind="stable")
            recs = recs.iloc[order]
        self.records = recs.reset_index(drop=True)
        missing = {"rid", "source", "entity"} - set(self.records.columns)
        if missing:
            raise ValueError(f"{self.name}: records lack columns {sorted(missing)}")
        for f in self.fields:
            self.records[f.name] = self.records[f.name].fillna("").astype(str)
        if self.records["rid"].duplicated().any():
            raise ValueError(f"{self.name}: duplicate record ids")

    @property
    def n(self) -> int:
        return len(self.records)

    @property
    def n_a(self) -> int:
        return int((self.records["source"] == "a").sum())

    def field_names(self) -> list[str]:
        return [f.name for f in self.fields]

    def truth_pairs(self) -> np.ndarray:
        """All true matching pairs, encoded as ``i * n + j`` (``i < j``), sorted."""
        recs = self.records
        idx = np.arange(self.n)
        df = pd.DataFrame({"idx": idx, "entity": recs["entity"].to_numpy()})
        if self.task == "link":
            a = df[recs["source"].to_numpy() == "a"]
            b = df[recs["source"].to_numpy() == "b"]
            merged = a.merge(b, on="entity", suffixes=("_i", "_j"))
        else:
            merged = df.merge(df, on="entity", suffixes=("_i", "_j"))
            merged = merged[merged["idx_i"] < merged["idx_j"]]
        return np.unique(encode(merged["idx_i"].to_numpy(), merged["idx_j"].to_numpy(), self.n))

    def splits(self, dev_fraction: float = 0.3) -> np.ndarray:
        """Per-record split label: True for dev, False for test.

        Assigned by a hash of the entity, so all records of one entity share a split.
        Thresholds are chosen on dev; every reported number is on test.
        """
        buckets = self.records["entity"].map(_bucket).to_numpy()
        return buckets < int(dev_fraction * 1000)


def _bucket(entity: str) -> int:
    return int(hashlib.sha256(str(entity).encode()).hexdigest()[:8], 16) % 1000


def encode(i: np.ndarray, j: np.ndarray, n: int) -> np.ndarray:
    i = np.asarray(i, dtype=np.int64)
    j = np.asarray(j, dtype=np.int64)
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    return lo * np.int64(n) + hi


def decode(codes: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    codes = np.asarray(codes, dtype=np.int64)
    return codes // n, codes % n
