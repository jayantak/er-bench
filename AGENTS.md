# AGENTS.md — working on er-bench

`CLAUDE.md` is a symlink to this file.

## What this is

A Python package (`src/erbench`) and CLI (`erbench`) that benchmarks entity resolution
methods. `results/` is generated: never edit `RESULTS.md`, `chart.svg` or the README
table between the `results:start` / `results:end` markers by hand. Run
`erbench run` (or `erbench report` after changing the report code) instead.

## Before you commit

```bash
pip install -e ".[splink,dev]"
ruff check . && ruff format --check .
pytest
```

CI runs the same, plus `erbench run -d febrl4 febrl3 --no-report` as a smoke test.

## Rules

- Only report numbers produced by `erbench run`. Never type a result by hand.
- Never commit source data (`data/` is ignored). New datasets download from their
  publisher, pin a SHA-256 where the file is stable, and get a `DATASETS.md` entry with
  license and attribution.
- Matchers must never see ground-truth id columns.
- Every method scores the same candidate pairs from `blocking.candidates`; a method's
  time covers its own feature work (no shared caches), so timing stays fair.
- Thresholds come from dev only; reported scores are test only.
- Update `ROADMAP.md` in the commit that changes status or next steps.
