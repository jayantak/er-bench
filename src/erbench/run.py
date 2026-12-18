"""Run methods on datasets and record every number in ``results/results.json``."""

from __future__ import annotations

import json
import platform
import time
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

import numpy as np

from erbench import __version__, datasets, methods
from erbench.blocking import candidates, total_pairs
from erbench.data import Dataset, decode
from erbench.methods import SkipMethod
from erbench.metrics import blocking, cluster_metrics, pairwise


def choose_threshold(scores: np.ndarray, labels: np.ndarray, n_truth: int) -> float:
    """Threshold maximizing F1 on the given (dev) pairs.

    ``n_truth`` counts all true dev pairs, including those blocking missed, so recall is
    honest. Predictions are ``score >= threshold``.
    """
    if n_truth == 0 or len(scores) == 0:
        return float("inf")
    order = np.argsort(-scores, kind="stable")
    s, y = scores[order], labels[order]
    tp = np.cumsum(y)
    npred = np.arange(1, len(s) + 1)
    f1 = 2 * tp / (npred + n_truth)
    # Only cut where the next score differs, so ties are never split.
    boundary = np.append(s[1:] != s[:-1], True)
    f1 = np.where(boundary, f1, -1)
    best = int(np.argmax(f1))
    return float(s[best]) if f1[best] > 0 else float("inf")


def error_profile(ds: Dataset, i: np.ndarray, j: np.ndarray) -> dict:
    """For a set of wrong pairs, how often each field is missing, equal or different."""
    out = {"pairs": int(len(i)), "fields": {}}
    if len(i) == 0:
        return out
    for f in ds.field_names():
        v = ds.records[f].to_numpy(dtype=object)
        left, right = v[i], v[j]
        missing = (left == "") | (right == "")
        equal = (left == right) & ~missing
        out["fields"][f] = {
            "missing": round(float(missing.mean()), 4),
            "equal": round(float(equal.mean()), 4),
            "different": round(float((~missing & ~equal).mean()), 4),
        }
    return out


def environment() -> dict:
    cpu = platform.processor() or ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    pkgs = {}
    for name in ["pandas", "numpy", "scikit-learn", "rapidfuzz", "splink", "duckdb"]:
        try:
            pkgs[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pkgs[name] = None
    import os

    return {
        "erbench": __version__,
        "python": platform.python_version(),
        "os": platform.system(),
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "packages": pkgs,
    }


def run_dataset(ds: Dataset, method_names: list[str], load_seconds: float) -> dict:
    n = ds.n
    truth = ds.truth_pairs()
    split_dev = ds.splits()
    ti, _ = decode(truth, n)
    truth_dev = truth[split_dev[ti]]
    truth_test = truth[~split_dev[ti]]

    t0 = time.perf_counter()
    cand = candidates(ds)
    block_seconds = time.perf_counter() - t0
    labels = np.isin(cand.codes, truth, assume_unique=True)
    dev = split_dev[cand.i]

    test_records = np.flatnonzero(~split_dev)
    entity = ds.records["entity"].to_numpy(dtype=object)
    sources = ds.records["source"].to_numpy(dtype=object)

    out: dict = {
        "task": ds.task,
        "description": ds.description,
        "source": ds.source,
        "license": ds.license,
        "records": n,
        "records_a": ds.n_a if ds.task == "link" else n,
        "records_b": n - ds.n_a if ds.task == "link" else 0,
        "true_pairs": int(len(truth)),
        "true_pairs_test": int(len(truth_test)),
        "load_seconds": round(load_seconds, 3),
        "blocking": {
            "keys": ds.blocking_keys,
            "seconds": round(block_seconds, 3),
            "skipped_blocks": cand.skipped_blocks,
            "skipped_pairs": cand.skipped_pairs,
            **blocking(cand.codes, truth, total_pairs(ds)),
            "pair_completeness_test": blocking(cand.codes, truth_test, 1)["pair_completeness"],
        },
        "methods": {},
    }
    scores_by_method: dict[str, np.ndarray] = {}
    for name in method_names:
        method = methods.REGISTRY[name]()
        if hasattr(method, "prior"):
            method.prior = scores_by_method
        t0 = time.perf_counter()
        try:
            scores = np.asarray(method.score(ds, cand, dev, labels), dtype=np.float64)
        except SkipMethod as exc:
            out["methods"][name] = {"skipped": str(exc)}
            print(f"  {ds.name}/{name}: skipped ({exc})")
            continue
        seconds = time.perf_counter() - t0
        scores_by_method[name] = scores
        if method.fixed_threshold is not None:
            threshold = method.fixed_threshold
        else:
            threshold = choose_threshold(scores[dev], labels[dev], len(truth_dev))
        predicted = scores >= threshold
        test_pred = predicted & ~dev
        pw = pairwise(cand.codes[test_pred], truth_test)
        clusters = cluster_metrics(
            n, cand.i[predicted], cand.j[predicted], entity, test_records, ds.task, sources
        )
        fp_mask = test_pred & ~labels
        fn_codes = np.setdiff1d(truth_test, cand.codes[test_pred & labels], assume_unique=True)
        fn_i, fn_j = decode(fn_codes, n)
        errors = {
            "false_positives": error_profile(ds, cand.i[fp_mask], cand.j[fp_mask]),
            "false_negatives": error_profile(ds, fn_i, fn_j),
        }
        usage = method.usage()
        out["methods"][name] = {
            "description": method.description,
            "supervised": method.supervised,
            "threshold": threshold,
            "seconds": round(seconds, 3),
            "seconds_per_10k_records": round(seconds / n * 10_000, 4),
            "pairwise": pw.as_dict(),
            **clusters,
            "errors": errors,
            "usage": usage.__dict__,
        }
        print(
            f"  {ds.name}/{name}: P={pw.precision:.3f} R={pw.recall:.3f} F1={pw.f1:.3f} "
            f"({seconds:.1f}s)"
        )
    return out


def run(dataset_names: list[str], method_names: list[str], out_path: Path) -> dict:
    results = {
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": environment(),
        "protocol": {
            "split": "records hashed by entity; 30% dev, 70% test",
            "threshold": "chosen to maximize F1 on dev pairs; all scores are on test pairs",
            "candidates": "shared by all methods (union of the dataset's blocking keys)",
        },
        "datasets": {},
    }
    if out_path.exists():
        previous = json.loads(out_path.read_text())
        results["datasets"] = previous.get("datasets", {})
    for name in dataset_names:
        print(f"{name}: loading")
        t0 = time.perf_counter()
        ds = datasets.load(name)
        load_seconds = time.perf_counter() - t0
        print(f"{name}: {ds.n} records, running {', '.join(method_names)}")
        results["datasets"][name] = run_dataset(ds, method_names, load_seconds)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, sort_keys=False) + "\n")
    return results
