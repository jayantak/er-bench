"""Splink (Fellegi-Sunter, trained without labels) on DuckDB.

Splink scores exactly the shared candidate pairs: we hand it the blocked pairs instead of
letting it block, so its numbers are comparable with every other method.

Training follows Splink's documented unsupervised workflow:

1. ``probability_two_random_records_match`` from a deterministic rule (all of the
   dataset's exact-match fields equal) with an assumed recall of 0.7, the value Splink's
   tutorials use;
2. ``u`` probabilities by random sampling;
3. ``m`` probabilities by expectation maximisation, once per blocking key (up to two).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from erbench.methods.base import Method, SkipMethod

SEED = 42


def _comparison(cl, field):
    if field.kind == "name":
        return cl.JaroWinklerAtThresholds(field.name, [0.92, 0.8])
    if field.kind == "text":
        return cl.JaroWinklerAtThresholds(field.name, [0.9, 0.7])
    if field.kind in ("code", "date"):
        return cl.LevenshteinAtThresholds(field.name, [1, 2])
    return cl.ExactMatch(field.name)


class SplinkFS(Method):
    name = "splink"
    description = (
        "Splink 5 Fellegi-Sunter model on DuckDB, trained unsupervised (random-sampling u, "
        "EM m), scoring the shared candidate pairs."
    )

    def score(self, ds, cand, dev, labels):
        try:
            import splink.comparison_library as cl
            from splink import Linker, SettingsCreator, block_on
            from splink.backends.duckdb import DuckDBAPI
        except ImportError as exc:  # pragma: no cover - optional extra
            raise SkipMethod("splink is not installed (pip install 'erbench[splink]')") from exc

        recs = ds.records
        cols = ["rid", *ds.field_names(), *ds.blocking_keys]
        frame = recs[cols].rename(columns={"rid": "unique_id"}).replace({"": None})

        db = DuckDBAPI()
        if ds.task == "link":
            names = ["a", "b"]
            tables = [
                db.register(
                    frame[recs["source"] == s].reset_index(drop=True), dataset_display_name=s
                )
                for s in names
            ]
            link_type = "link_only"
        else:
            names = ["records"]
            tables = [db.register(frame, dataset_display_name="records")]
            link_type = "dedupe_only"

        settings = SettingsCreator(
            link_type=link_type,
            comparisons=[_comparison(cl, f) for f in ds.fields],
            blocking_rules_to_generate_predictions=[block_on(k) for k in ds.blocking_keys],
            retain_matching_columns=False,
        )
        linker = Linker(tables, settings, log_level=logging.WARNING)
        linker.training.estimate_probability_two_random_records_match(
            [block_on(*ds.exact_fields)], recall=0.7
        )
        linker.training.estimate_u_using_random_sampling(max_pairs=2e6, seed=SEED)
        for key in ds.blocking_keys[:2]:
            linker.training.estimate_parameters_using_expectation_maximisation(block_on(key))

        src = recs["source"].to_numpy()
        rid = recs["rid"].to_numpy(dtype=object).astype(str)

        def join_key(idx: np.ndarray) -> np.ndarray:
            # Splink's blocked-pairs ids: "<table>-__-<id>" for linking, plain id for dedup.
            if ds.task == "dedup":
                return rid[idx]
            table = np.where(src[idx] == "a", names[0], names[1]).astype(str)
            return np.char.add(np.char.add(table, "-__-"), rid[idx])

        pairs = pd.DataFrame(
            {"match_key": "0", "join_key_l": join_key(cand.i), "join_key_r": join_key(cand.j)}
        )
        linker.table_management.register_blocked_pairs_for_predict(db.register(pairs))
        pred = linker.inference.predict().as_pandas_dataframe()
        if ds.task == "link":
            left = pred["source_dataset_l"].astype(str) + "-__-" + pred["unique_id_l"].astype(str)
            right = pred["source_dataset_r"].astype(str) + "-__-" + pred["unique_id_r"].astype(str)
        else:
            left, right = pred["unique_id_l"].astype(str), pred["unique_id_r"].astype(str)
        scored = pd.DataFrame({"l": left, "r": right, "p": pred["match_probability"]})
        # Splink may put either record on the left; accept both orientations.
        both = pd.concat([scored, scored.rename(columns={"l": "r", "r": "l"})])
        both = both.drop_duplicates(subset=["l", "r"])
        merged = pairs.merge(
            both, left_on=["join_key_l", "join_key_r"], right_on=["l", "r"], how="left"
        )
        out = merged["p"].to_numpy(dtype=np.float64)
        missing = int(np.isnan(out).sum())
        if missing:
            raise RuntimeError(f"splink returned no score for {missing} candidate pairs")
        return out.astype(np.float32)
