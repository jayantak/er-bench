"""Evaluation metrics.

Pairwise: precision, recall and F1 over predicted vs true matching pairs.
Blocking: pair completeness (share of true pairs that survive blocking) and reduction
ratio (share of all possible pairs that blocking removes).
Cluster: predicted pairs are closed transitively (connected components), then scored
with B-cubed precision/recall/F1 and with pairwise F1 over the closed clusters.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass

import numpy as np

from erbench.data import encode


@dataclass
class PRF:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int

    def as_dict(self) -> dict:
        return asdict(self)


def prf(tp: int, fp: int, fn: int) -> PRF:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return PRF(p, r, f, tp, fp, fn)


def pairwise(pred_codes: np.ndarray, truth_codes: np.ndarray) -> PRF:
    pred = np.unique(pred_codes)
    truth = np.unique(truth_codes)
    tp = int(np.isin(pred, truth, assume_unique=True).sum())
    return prf(tp, len(pred) - tp, len(truth) - tp)


def blocking(cand_codes: np.ndarray, truth_codes: np.ndarray, total: int) -> dict:
    found = int(np.isin(truth_codes, cand_codes).sum())
    return {
        "candidates": int(len(cand_codes)),
        "pair_completeness": found / len(truth_codes) if len(truth_codes) else 1.0,
        "reduction_ratio": 1 - len(cand_codes) / total if total else 0.0,
    }


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = np.arange(n)

    def find(self, x: int) -> int:
        p = self.parent
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:
            p[x], x = root, p[x]
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def clusters_from_pairs(n: int, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Cluster label per record from predicted pairs (connected components)."""
    uf = UnionFind(n)
    for a, b in zip(i.tolist(), j.tolist(), strict=True):
        uf.union(a, b)
    return np.array([uf.find(x) for x in range(n)])


def _pairs_within(labels: np.ndarray, members: np.ndarray, n: int) -> np.ndarray:
    groups: dict[int, list[int]] = defaultdict(list)
    for idx in members.tolist():
        groups[int(labels[idx])].append(idx)
    out = []
    for g in groups.values():
        if len(g) > 1:
            arr = np.array(g)
            ii, jj = np.triu_indices(len(arr), 1)
            out.append(encode(arr[ii], arr[jj], n))
    return np.concatenate(out) if out else np.array([], dtype=np.int64)


def bcubed(pred: np.ndarray, true: np.ndarray, members: np.ndarray) -> PRF:
    """B-cubed over ``members`` (record indices), using cluster labels restricted to them."""
    pred_m, true_m = pred[members], true[members]
    # Size of each record's predicted cluster, true cluster, and their overlap.
    _, p_inv, p_counts = np.unique(pred_m, return_inverse=True, return_counts=True)
    _, t_inv, t_counts = np.unique(true_m, return_inverse=True, return_counts=True)
    joint = p_inv.astype(np.int64) * (t_inv.max() + 1) + t_inv
    _, j_inv, j_counts = np.unique(joint, return_inverse=True, return_counts=True)
    overlap = j_counts[j_inv]
    p = float(np.mean(overlap / p_counts[p_inv])) if len(members) else 0.0
    r = float(np.mean(overlap / t_counts[t_inv])) if len(members) else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return PRF(p, r, f, 0, 0, 0)


def cluster_metrics(
    n: int,
    pred_i: np.ndarray,
    pred_j: np.ndarray,
    true_labels: np.ndarray,
    members: np.ndarray,
    task: str,
    sources: np.ndarray,
) -> dict:
    """Cluster-level scores on the records in ``members`` (the test split).

    Only predicted pairs with both records in ``members`` are used. For linkage tasks the
    closed-cluster pairwise score counts only cross-source pairs, as the pairwise score does.
    """
    in_m = np.zeros(n, dtype=bool)
    in_m[members] = True
    keep = in_m[pred_i] & in_m[pred_j]
    labels = clusters_from_pairs(n, pred_i[keep], pred_j[keep])
    _, true_int = np.unique(true_labels, return_inverse=True)
    closed_pred = _pairs_within(labels, members, n)
    closed_true = _pairs_within(true_int, members, n)
    if task == "link":

        def cross(codes: np.ndarray) -> np.ndarray:
            a, b = codes // n, codes % n
            return codes[sources[a] != sources[b]]

        closed_pred, closed_true = cross(closed_pred), cross(closed_true)
    return {
        "bcubed": bcubed(labels, true_int, members).as_dict(),
        "closure_pairwise": pairwise(closed_pred, closed_true).as_dict(),
    }
