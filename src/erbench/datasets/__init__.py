"""Dataset registry. Each loader returns an :class:`erbench.data.Dataset`."""

from __future__ import annotations

from collections.abc import Callable

from erbench.data import Dataset


def _febrl3() -> Dataset:
    from erbench.datasets.febrl import febrl3

    return febrl3()


def _febrl4() -> Dataset:
    from erbench.datasets.febrl import febrl4

    return febrl4()


def _baseball() -> Dataset:
    from erbench.datasets.baseball import baseball

    return baseball()


def _leipzig(name: str) -> Callable[[], Dataset]:
    def load() -> Dataset:
        from erbench.datasets import leipzig

        return leipzig.load(name)

    return load


REGISTRY: dict[str, Callable[[], Dataset]] = {
    "febrl4": _febrl4,
    "febrl3": _febrl3,
    "baseball": _baseball,
    "dblp_acm": _leipzig("dblp_acm"),
    "abt_buy": _leipzig("abt_buy"),
}

# Datasets whose results are in results/RESULTS.md. The Leipzig sets are wired up but
# not yet run (see ROADMAP.md).
DEFAULT = ["febrl4", "febrl3", "baseball"]


def load(name: str) -> Dataset:
    try:
        return REGISTRY[name]()
    except KeyError:
        raise SystemExit(f"unknown dataset {name!r}; choose from {sorted(REGISTRY)}") from None
