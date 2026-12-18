import numpy as np

from erbench.blocking import candidates, total_pairs
from erbench.data import decode, encode
from erbench.metrics import bcubed, blocking, cluster_metrics, pairwise, prf
from erbench.run import choose_threshold


def pairs_of(ds, codes):
    i, j = decode(codes, ds.n)
    rid = ds.records["rid"].to_numpy()
    return {(rid[a], rid[b]) for a, b in zip(i, j, strict=True)}


def test_truth_pairs_link(toy_link):
    assert pairs_of(toy_link, toy_link.truth_pairs()) == {("a1", "b1"), ("a2", "b2")}


def test_truth_pairs_dedup(toy_dedup):
    assert pairs_of(toy_dedup, toy_dedup.truth_pairs()) == {("a1", "b1"), ("a2", "b2")}


def test_linkage_orders_source_a_first(toy_link):
    assert list(toy_link.records["source"]) == ["a", "a", "a", "b", "b", "b"]


def test_splits_keep_entities_together(toy_link):
    dev = toy_link.splits(dev_fraction=0.5)
    ent = toy_link.records["entity"].to_numpy()
    for e in set(ent):
        assert len(set(dev[ent == e])) == 1


def test_encode_is_order_free():
    assert (
        encode(np.array([3]), np.array([1]), 10)[0] == encode(np.array([1]), np.array([3]), 10)[0]
    )


def test_candidates_link_only_cross_source(toy_link):
    cand = candidates(toy_link)
    assert pairs_of(toy_link, cand.codes) == {("a1", "b1"), ("a2", "b2"), ("a3", "b3")}
    assert total_pairs(toy_link) == 9


def test_candidates_dedup(toy_dedup):
    cand = candidates(toy_dedup)
    assert len(cand) == 3


def test_oversized_blocks_are_skipped_and_counted(toy_link):
    cand = candidates(toy_link, max_block_pairs=0)
    assert len(cand) == 0
    assert cand.skipped_blocks == 3


def test_prf():
    r = prf(tp=8, fp=2, fn=8)
    assert (round(r.precision, 3), round(r.recall, 3), round(r.f1, 3)) == (0.8, 0.5, 0.615)
    assert prf(0, 0, 0).f1 == 0.0


def test_pairwise_counts_duplicates_once():
    r = pairwise(np.array([1, 1, 2, 3]), np.array([1, 2, 4]))
    assert (r.tp, r.fp, r.fn) == (2, 1, 1)


def test_blocking_metrics():
    b = blocking(np.array([1, 2, 3]), np.array([1, 5]), total=100)
    assert b["pair_completeness"] == 0.5
    assert b["reduction_ratio"] == 0.97


def test_bcubed_perfect_and_merged():
    true = np.array([0, 0, 1, 1])
    assert bcubed(true, true, np.arange(4)).f1 == 1.0
    merged = bcubed(np.zeros(4, dtype=int), true, np.arange(4))
    assert merged.recall == 1.0 and merged.precision == 0.5


def test_cluster_metrics_closes_transitively(toy_dedup):
    # Predict a1-b1 and b1-a2: closure also links a1-a2, which is wrong.
    rid = list(toy_dedup.records["rid"])
    i = np.array([rid.index("a1"), rid.index("b1")])
    j = np.array([rid.index("b1"), rid.index("a2")])
    m = cluster_metrics(
        toy_dedup.n,
        i,
        j,
        toy_dedup.records["entity"].to_numpy(),
        np.arange(toy_dedup.n),
        "dedup",
        toy_dedup.records["source"].to_numpy(),
    )
    cp = m["closure_pairwise"]
    # Cluster {a1, b1, a2}: a1-b1 is right; a1-a2 and b1-a2 are wrong.
    assert (cp["tp"], cp["fp"]) == (1, 2)


def test_choose_threshold_maximizes_f1():
    scores = np.array([0.9, 0.8, 0.7, 0.2])
    labels = np.array([True, True, False, False])
    assert choose_threshold(scores, labels, n_truth=2) == 0.8


def test_choose_threshold_does_not_split_ties():
    scores = np.array([0.9, 0.5, 0.5])
    labels = np.array([True, True, False])
    assert choose_threshold(scores, labels, n_truth=2) in (0.9, 0.5)


def test_choose_threshold_no_truth():
    assert choose_threshold(np.array([0.5]), np.array([False]), 0) == float("inf")
