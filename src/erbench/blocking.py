"""Shared candidate generation.

Every method scores the same candidate pairs, so differences in the results come from
the matcher, not from blocking. A pair is a candidate when the two records share the
value of at least one of the dataset's blocking keys (an empty key never matches).
Blocks whose pair count exceeds ``max_block_pairs`` are skipped and counted, so a
degenerate key cannot blow up the run; the count is reported with the results.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from erbench.data import Dataset, encode


@dataclass
class Candidates:
    i: np.ndarray
    j: np.ndarray
    codes: np.ndarray  # encode(i, j, n), sorted and unique
    skipped_blocks: int
    skipped_pairs: int

    def __len__(self) -> int:
        return len(self.codes)


def _pairs_for_key(
    keys: np.ndarray, sources: np.ndarray, task: str, n: int, max_block_pairs: int
) -> tuple[np.ndarray, int, int]:
    df = pd.DataFrame({"key": keys, "src": sources, "idx": np.arange(n)})
    df = df[df["key"] != ""]
    if task == "link":
        a = df[df["src"] == "a"]
        b = df[df["src"] == "b"]
        sizes = (
            a.groupby("key")
            .size()
            .rename("na")
            .to_frame()
            .join(b.groupby("key").size().rename("nb"), how="inner")
        )
        sizes["pairs"] = sizes["na"] * sizes["nb"]
    else:
        sizes = df.groupby("key").size().rename("na").to_frame()
        sizes["pairs"] = sizes["na"] * (sizes["na"] - 1) // 2
    too_big = sizes[sizes["pairs"] > max_block_pairs]
    keep = sizes.index[(sizes["pairs"] > 0) & (sizes["pairs"] <= max_block_pairs)]
    df = df[df["key"].isin(keep)]
    if task == "link":
        a = df[df["src"] == "a"][["key", "idx"]]
        b = df[df["src"] == "b"][["key", "idx"]]
        m = a.merge(b, on="key", suffixes=("_i", "_j"))
    else:
        d = df[["key", "idx"]]
        m = d.merge(d, on="key", suffixes=("_i", "_j"))
        m = m[m["idx_i"] < m["idx_j"]]
    codes = encode(m["idx_i"].to_numpy(), m["idx_j"].to_numpy(), n)
    return codes, len(too_big), int(too_big["pairs"].sum())


def candidates(ds: Dataset, max_block_pairs: int = 1_000_000) -> Candidates:
    n = ds.n
    sources = ds.records["source"].to_numpy()
    all_codes = []
    skipped_blocks = skipped_pairs = 0
    for key in ds.blocking_keys:
        codes, sb, sp = _pairs_for_key(
            ds.records[key].to_numpy(dtype=object), sources, ds.task, n, max_block_pairs
        )
        all_codes.append(codes)
        skipped_blocks += sb
        skipped_pairs += sp
    codes = np.unique(np.concatenate(all_codes)) if all_codes else np.array([], dtype=np.int64)
    return Candidates(codes // n, codes % n, codes, skipped_blocks, skipped_pairs)


def total_pairs(ds: Dataset) -> int:
    if ds.task == "link":
        return ds.n_a * (ds.n - ds.n_a)
    return ds.n * (ds.n - 1) // 2
