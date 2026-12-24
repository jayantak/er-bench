# Roadmap

## Status (2026-12-24)

Working end to end on three datasets and five methods:

- Harness: loaders, shared blocking, entity-level dev/test split, dev-tuned thresholds,
  pairwise and cluster metrics, error breakdown by field, report and chart generated
  from `results/results.json`.
- Datasets run: `febrl4`, `febrl3`, `baseball` (27,353 × 528,405 real people).
- Methods run: `exact`, `rules`, `tfidf`, `logreg`, `splink`.
- Tests: 30 pytest tests; ruff lint and format. CI runs both on Febrl (no downloads).

Built but not run yet:

- `splink+llm`: needs an Anthropic API key, a model id and per-token prices.
- `dblp_acm`, `abt_buy`: loaders not yet run against the real downloads.

## Next steps, in order

1. **`erbench faults`**: break one comparator at a time (empty it, make it constant, swap
   two columns) and report the F1 change twice: once with the method trained again on the
   broken data, and once with the clean model kept. The question is whether retraining
   hides a dead comparator. Include a check for empty or constant output.
2. **v0.1 release**: tag, write a short post on the fault results, link it from the README.
3. **Alarms without labels**: tell a broken comparator from a real change in the data, for
   a model that is already in production. Start with a stored baseline for each
   comparator's output, and report detections next to false alarms on harmless changes.

## Later

- **LLM hybrid**: `splink+llm` cannot run on `baseball` with its default settings. The
  unsure band holds more pairs than `ERBENCH_LLM_MAX_PAIRS` allows, and few of them are
  true matches. Choose the band on dev first, then set `ANTHROPIC_API_KEY`,
  `ERBENCH_LLM_MODEL` and the two price variables, and commit `results/llm-cache/`.
- **Leipzig datasets**: run `erbench fetch dblp_acm abt_buy`, pin the printed SHA-256
  hashes in `datasets/leipzig.py`, check record counts against the paper, then run.
- **Embeddings**: a sentence-embedding bi-encoder and a cross-encoder re-ranker, run on
  CPU, with model and version recorded in the results.
- **WDC Products**, if its license allows a download script.

## Ideas

- Error browser: a static HTML page of each method's hardest missed and wrong pairs.
- Blocking study: show how pair completeness and run time trade off per blocking key.
- Active learning: how many labelled pairs logistic regression needs to beat Splink.
