# Roadmap

## Status (2026-12-18)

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

1. **Run the LLM hybrid** on all three datasets: set `ANTHROPIC_API_KEY`,
   `ERBENCH_LLM_MODEL` and the two price variables, run
   `erbench run -m splink splink+llm`, and commit `results/llm-cache/` so reruns are
   free. Add a dollars-per-10k-records column to the report from the recorded usage.
2. **Leipzig datasets**: run `erbench fetch dblp_acm abt_buy`, pin the printed SHA-256
   hashes in `datasets/leipzig.py`, check record counts against the paper, then run.
   Abt-Buy is the hard one (product text), which is where TF-IDF and the LLM should
   separate from the rest.
3. **Embeddings**: a sentence-embedding bi-encoder (cosine on whole records) and a
   cross-encoder re-ranker as two more methods, run on CPU, with model and version
   recorded in the results.
4. **WDC Products** (Web Data Commons product matching) as a larger, harder product
   dataset, if its license allows a download script.
5. **v0.1 release**: tag, write a short post on the findings (cost per point of F1, where
   each method fails), link it from the README.

## Ideas

- Error browser: a static HTML page of each method's hardest missed and wrong pairs.
- Blocking study: show how pair completeness and run time trade off per blocking key.
- Active learning: how many labelled pairs logistic regression needs to beat Splink.
