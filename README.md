# er-bench

A reproducible benchmark for **entity resolution**: deciding which records, in one table
or across two, describe the same real-world thing. It runs classic matchers, a
probabilistic Fellegi-Sunter model (Splink) and a supervised model on the same candidate
pairs, with the same split and the same metrics, and writes every number in the results
from code.

**First finding.** On the real dataset here (27,353 Retrosheet people linked into a
528,405-person register), unsupervised Splink scores 97.6 F1, within 0.2 points of a
supervised logistic regression trained on labelled pairs, while simple rules and TF-IDF
lose precision to namesakes. Most pairs that the best two methods still miss have a
birth date missing on one side. On the synthetic Febrl data every method but exact
matching is above 99 F1, so those datasets mostly test blocking.

![F1 against time per 10k records](results/chart.svg)

## Results

Test split, percentages. Full tables, blocking quality and a field-by-field breakdown of
each method's errors are in [results/RESULTS.md](results/RESULTS.md).

<!-- results:start -->
| Dataset | Method | Precision | Recall | F1 | Cluster F1 | Seconds | Sec / 10k records |
|---|---|---:|---:|---:|---:|---:|---:|
| febrl4 | tfidf | 100.0 | 99.8 | **99.9** | 99.9 | 0.31 | 0.312 |
| febrl4 | logreg (supervised) | 100.0 | 99.7 | **99.8** | 99.8 | 0.12 | 0.116 |
| febrl4 | splink | 100.0 | 99.7 | **99.8** | 99.8 | 3.08 | 3.081 |
| febrl4 | rules | 99.9 | 99.7 | **99.8** | 99.7 | 0.10 | 0.103 |
| febrl4 | exact | 100.0 | 41.4 | **58.6** | 58.6 | 0.00 | 0.004 |
| febrl3 | splink | 100.0 | 98.5 | **99.3** | 99.7 | 2.53 | 5.065 |
| febrl3 | tfidf | 100.0 | 98.5 | **99.2** | 99.7 | 0.17 | 0.341 |
| febrl3 | logreg (supervised) | 99.8 | 98.5 | **99.1** | 99.2 | 0.07 | 0.135 |
| febrl3 | rules | 99.8 | 98.2 | **99.0** | 99.6 | 0.06 | 0.126 |
| febrl3 | exact | 100.0 | 29.3 | **45.3** | 45.3 | 0.00 | 0.007 |
| baseball | logreg (supervised) | 99.4 | 96.3 | **97.8** | 97.9 | 1.38 | 0.025 |
| baseball | splink | 99.4 | 95.9 | **97.6** | 97.7 | 4.67 | 0.084 |
| baseball | tfidf | 94.3 | 96.9 | **95.6** | 96.3 | 8.07 | 0.145 |
| baseball | exact | 99.8 | 85.2 | **92.0** | 92.0 | 0.08 | 0.002 |
| baseball | rules | 89.9 | 93.4 | **91.6** | 92.4 | 0.67 | 0.012 |
<!-- results:end -->

"Cluster F1" is pairwise F1 after taking the transitive closure of predicted pairs, which
is what a downstream table of resolved entities would contain. Seconds cover scoring
only; blocking is shared and reported separately.

## Quickstart

Python 3.11 or later.

```bash
git clone https://github.com/jayantak/er-bench
cd er-bench
python -m venv .venv && . .venv/bin/activate
pip install -e ".[splink,dev]"

erbench list                      # datasets and methods
erbench run -d febrl4 febrl3      # offline: Febrl ships inside the recordlinkage package
erbench run                       # all default datasets; downloads about 70 MB on first run
pytest
```

`erbench run` rewrites `results/results.json`, `results/RESULTS.md`, the chart and the
table above. Downloads go to `./data` (or `$ERBENCH_DATA`) and are checked against pinned
SHA-256 hashes.

## How it works

1. **Load** a dataset into one table of records with a hidden entity id, a list of typed
   fields (name, text, code, date, year) and blocking keys.
2. **Split** by entity: a hash of each true entity id puts it in dev (30%) or test (70%),
   so all records of one person share a side. A candidate pair counts toward the side of
   its first record. Its second record can be on the other side, but such a pair is always
   a non-match, because both records of a true pair belong to one entity.
3. **Block** once per dataset: candidate pairs are the union of records sharing any
   blocking key (for example soundex of surname plus year of birth). Pair completeness
   caps every method's recall, so it is reported.
4. **Score** every candidate pair with each method.
5. **Threshold** each method at the score that maximizes F1 on dev; report on test.
6. **Measure** pairwise precision, recall and F1, cluster metrics (closure F1 and
   B-cubed), time, and where each method's errors come from.

## Methods

| Method | What it does | Needs labels |
|---|---|---|
| `exact` | Match when every key field is non-empty and identical after cleaning | no |
| `rules` | Mean of per-field similarities (Jaro-Winkler for names, token sort for text, edit distance for dates, exact for codes) | no (dev picks the threshold) |
| `tfidf` | Cosine similarity of character 3-gram TF-IDF vectors of the whole record | no (dev picks the threshold) |
| `logreg` | Logistic regression on per-field similarities and missing-value flags | yes, dev pairs |
| `splink` | Splink 5 Fellegi-Sunter model, trained with EM on the data, on DuckDB | no (dev picks the threshold) |
| `splink+llm` | Splink, with an LLM yes/no judge on the pairs Splink is unsure about | no; needs an API key |

`splink+llm` is implemented but **has not been run yet**: it needs an Anthropic API key
and a model id (see `src/erbench/methods/llm.py`). Every response is cached so a
committed cache makes reruns free, and the run refuses to start if too many pairs would
go to the model.

## Datasets

| Name | Task | Records | Source | Ground truth |
|---|---|---|---|---|
| `febrl4` | link two files | 5,000 × 5,000 | Febrl synthetic people (Christen 2008), via the `recordlinkage` package | generator ids |
| `febrl3` | dedup one file | 5,000 | same | generator ids |
| `baseball` | link two files | 27,353 × 528,405 | Retrosheet biographical file and Chadwick Baseball Bureau Persons Register, pinned commits | the register's Retrosheet id column, hidden from matchers |
| `dblp_acm` | link two files | about 2,600 × 2,300 | Leipzig benchmark datasets | published mapping; **loader not yet run** |
| `abt_buy` | link two files | about 1,100 × 1,100 | Leipzig benchmark datasets | published mapping; **loader not yet run** |

No source data is stored in this repo; each loader downloads it from its publisher.
Licenses and attribution are in [DATASETS.md](DATASETS.md).

## Adding a method or dataset

- A method is a subclass of `erbench.methods.base.Method` with a `score(ds, cand, dev, labels)`
  that returns one score per candidate pair. Register it in `erbench/methods/__init__.py`.
- A dataset is a function returning `erbench.data.Dataset`. Register it in
  `erbench/datasets/__init__.py` and document its license in `DATASETS.md`.

## Limitations

- Results come from one run on one machine (4 CPUs); timings will vary. Accuracy is
  deterministic: two full runs gave identical scores.
- Two of three datasets are synthetic. The Leipzig product and bibliography datasets, and
  embedding models, are next; see [ROADMAP.md](ROADMAP.md).
- The baseball ground truth is only as complete as the register's Retrosheet ids.

## License

Code: MIT, see [LICENSE](LICENSE). Data: each source's own terms, see
[DATASETS.md](DATASETS.md).

The information used here was obtained free of charge from and is copyrighted by
Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org". The
Chadwick Baseball Bureau Persons Register is made available under the
[Open Data Commons Attribution License (ODC-By 1.0)](https://opendatacommons.org/licenses/by/1-0/).
