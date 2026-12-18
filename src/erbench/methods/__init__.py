"""Method registry."""

from __future__ import annotations

from collections.abc import Callable

from erbench.methods.base import Method, SkipMethod, Usage
from erbench.methods.classic import Exact, LogReg, Rules, TfIdf


def _splink() -> Method:
    from erbench.methods.splink_fs import SplinkFS

    return SplinkFS()


def _llm() -> Method:
    from erbench.methods.llm import LLMHybrid

    return LLMHybrid()


REGISTRY: dict[str, Callable[[], Method]] = {
    "exact": Exact,
    "rules": Rules,
    "tfidf": TfIdf,
    "logreg": LogReg,
    "splink": _splink,
    "splink+llm": _llm,
}
DEFAULT = ["exact", "rules", "tfidf", "logreg", "splink", "splink+llm"]

__all__ = ["DEFAULT", "REGISTRY", "Method", "SkipMethod", "Usage"]
