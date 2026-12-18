"""The method contract.

A method scores every candidate pair (higher = more likely the same entity). The runner
picks the decision threshold that maximizes F1 on the dev split and reports test-split
numbers only, so no method is tuned on the data it is scored on.

``dev`` is a boolean mask over candidates (True where the pair's first record is in the
dev split) and ``labels`` holds the truth for every candidate. Only supervised methods may
read labels, and only where ``dev`` is True.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from erbench.blocking import Candidates
from erbench.data import Dataset


@dataclass
class Usage:
    """Resources a run consumed beyond wall-clock time (for priced APIs)."""

    calls: int = 0
    cached_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    dollars: float | None = None
    notes: list[str] = field(default_factory=list)


class Method:
    name: str = "base"
    description: str = ""
    supervised: bool = False
    # A method whose scores are already decisions (0/1) sets this, so no threshold is tuned.
    fixed_threshold: float | None = None

    def score(
        self, ds: Dataset, cand: Candidates, dev: np.ndarray, labels: np.ndarray
    ) -> np.ndarray:
        raise NotImplementedError

    def usage(self) -> Usage:
        return Usage()


class SkipMethod(Exception):
    """Raised when a method cannot run here (missing optional dependency or API key)."""
