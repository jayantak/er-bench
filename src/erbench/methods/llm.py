"""Hybrid: Splink decides confident pairs, an LLM judges only the unsure band.

For every candidate pair, the Splink score is kept when it is outside ``[low, high]``.
Pairs inside the band go to an LLM with a yes/no prompt; "yes" scores 1.0 and "no" 0.0.

Every response is cached in ``results/llm-cache/<dataset>.jsonl`` keyed by a hash of the
model and prompt, so a committed cache lets anyone rerun the benchmark without paying.
Token counts come from the API's own usage field; dollars are computed only from prices
you pass in (we do not hard-code prices, which change).

Configuration (environment variables):

* ``ANTHROPIC_API_KEY``: required for uncached calls.
* ``ERBENCH_LLM_MODEL``: model id to call. Required.
* ``ERBENCH_PRICE_INPUT_PER_MTOK`` / ``ERBENCH_PRICE_OUTPUT_PER_MTOK``: US dollars per
  million tokens, for the cost column. Optional.
* ``ERBENCH_LLM_MAX_PAIRS``: refuse to run if the band holds more pairs than this
  (default 2000), so a run never spends more than you expect.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

import numpy as np

from erbench.methods.base import Method, SkipMethod, Usage

API_URL = "https://api.anthropic.com/v1/messages"
PROMPT = (
    "You are matching records for entity resolution.\n"
    "Do Record A and Record B refer to the same real-world {thing}?\n\n"
    "Record A:\n{a}\n\nRecord B:\n{b}\n\n"
    "Answer with exactly one word: yes or no."
)

# (prompt, model) -> (answer text, input tokens, output tokens)
Client = Callable[[str, str], tuple[str, int, int]]


def anthropic_client(prompt: str, model: str) -> tuple[str, int, int]:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise SkipMethod("ANTHROPIC_API_KEY is not set and the response is not cached")
    body = json.dumps(
        {"model": model, "max_tokens": 5, "messages": [{"role": "user", "content": prompt}]}
    ).encode()
    req = urllib.request.Request(
        API_URL,
        data=body,
        headers={
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
    )
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = json.load(resp)
            text = "".join(b.get("text", "") for b in data.get("content", []))
            usage = data.get("usage", {})
            return text, int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
        except urllib.error.HTTPError as err:
            if err.code in (429, 500, 529) and attempt < 4:
                time.sleep(2**attempt)
                continue
            raise
    raise RuntimeError("unreachable")


def format_record(values: dict[str, str]) -> str:
    return "\n".join(f"- {k}: {v if v else '(missing)'}" for k, v in values.items())


def parse_answer(text: str) -> bool | None:
    word = text.strip().lower().strip(".!\"' ")
    if word.startswith("yes"):
        return True
    if word.startswith("no"):
        return False
    return None


class LLMHybrid(Method):
    name = "splink+llm"
    description = (
        "Splink scores every pair; an LLM gives a yes/no verdict on pairs Splink is unsure "
        "about (match probability between 0.05 and 0.95)."
    )
    requires = "splink"

    def __init__(
        self,
        client: Client | None = None,
        cache_dir: Path | None = None,
        low: float = 0.05,
        high: float = 0.95,
    ) -> None:
        self.client = client or anthropic_client
        self.cache_dir = cache_dir or Path("results/llm-cache")
        self.low, self.high = low, high
        self.prior: dict[str, np.ndarray] = {}
        self._usage = Usage()

    def usage(self) -> Usage:
        return self._usage

    def score(self, ds, cand, dev, labels):
        model = os.environ.get("ERBENCH_LLM_MODEL")
        if not model:
            raise SkipMethod("set ERBENCH_LLM_MODEL to run the LLM method")
        if "splink" not in self.prior:
            raise SkipMethod("needs the splink method's scores in the same run")
        base = self.prior["splink"].astype(np.float32).copy()
        band = np.flatnonzero((base >= self.low) & (base <= self.high))
        limit = int(os.environ.get("ERBENCH_LLM_MAX_PAIRS", "2000"))
        if len(band) > limit:
            raise SkipMethod(
                f"{len(band)} pairs in the unsure band exceeds ERBENCH_LLM_MAX_PAIRS={limit}"
            )
        thing = "person" if ds.name.startswith(("febrl", "baseball")) else "entity"
        fields = ds.field_names()
        values = ds.records[fields].to_numpy(dtype=object)
        cache_path = self.cache_dir / f"{ds.name}.jsonl"
        cache = _load_cache(cache_path)
        unparsed = 0
        with _CacheWriter(cache_path) as writer:
            for k in band.tolist():
                a = format_record(dict(zip(fields, values[cand.i[k]], strict=True)))
                b = format_record(dict(zip(fields, values[cand.j[k]], strict=True)))
                prompt = PROMPT.format(thing=thing, a=a, b=b)
                key = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()
                if key in cache:
                    hit = cache[key]
                    self._usage.cached_calls += 1
                else:
                    text, tin, tout = self.client(prompt, model)
                    hit = {"key": key, "model": model, "answer": text, "in": tin, "out": tout}
                    writer.write(hit)
                    cache[key] = hit
                    self._usage.calls += 1
                self._usage.input_tokens += int(hit["in"])
                self._usage.output_tokens += int(hit["out"])
                verdict = parse_answer(hit["answer"])
                if verdict is None:
                    unparsed += 1
                    continue  # keep the Splink score
                base[k] = 1.0 if verdict else 0.0
        if unparsed:
            self._usage.notes.append(f"{unparsed} answers were not yes/no; kept Splink score")
        self._usage.notes.append(f"{len(band)} of {len(cand)} candidate pairs sent to the LLM")
        pin = os.environ.get("ERBENCH_PRICE_INPUT_PER_MTOK")
        pout = os.environ.get("ERBENCH_PRICE_OUTPUT_PER_MTOK")
        if pin and pout:
            self._usage.dollars = (
                self._usage.input_tokens * float(pin) + self._usage.output_tokens * float(pout)
            ) / 1e6
        return base


def _load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            out[row["key"]] = row
    return out


class _CacheWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.fh = None

    def __enter__(self):
        return self

    def write(self, row: dict) -> None:
        if self.fh is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.fh = self.path.open("a")
        self.fh.write(json.dumps(row, sort_keys=True) + "\n")
        self.fh.flush()

    def __exit__(self, *exc):
        if self.fh is not None:
            self.fh.close()
