# Results

Generated 2026-12-18T11:33:35Z by `erbench run`; every number below is read from [`results.json`](results.json).

Protocol: each dataset's records are split by a hash of their true entity, 30% dev and 70% test. Each method's decision threshold is the one that maximizes F1 on dev; all scores shown are on test. All methods score the same candidate pairs.

## Accuracy and speed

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

![F1 against time](chart.svg)

## Blocking

Pair completeness is the share of true pairs that survive blocking, so it caps every method's recall. Reduction ratio is the share of all possible pairs blocking removes.

| Dataset | Task | Records | True pairs | Candidates | Pair completeness | Reduction ratio | Blocking seconds |
|---|---|---:|---:|---:|---:|---:|---:|
| febrl4 | link | 5,000 × 5,000 | 5,000 | 31,482 | 99.8% | 99.8741% | 0.05 |
| febrl3 | dedup | 5,000 | 6,538 | 18,692 | 98.6% | 99.8504% | 0.03 |
| baseball | link | 27,353 × 528,405 | 25,631 | 128,987 | 99.4% | 99.9991% | 3.45 |

## Where methods fail

For each method's test errors (missed true pairs and wrong predicted pairs), each cell shows the share of those pairs where the field differs / is missing on one side. Fields that are rarely different or missing in the missed pairs are not what the method stumbles on.

### febrl4

| Method | Error | Pairs | given_name | surname | street_number | address_1 | address_2 | suburb | postcode | state | date_of_birth | soc_sec_id |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exact | missed | 2,048 | 50.6 / 8.5 | 52.8 / 3.9 | 9.7 / 6.5 | 32.7 / 4.0 | 29.3 / 17.4 | 21.2 / 2.1 | 14.9 / 0.0 | 3.0 / 2.3 | 11.0 / 6.7 | 7.9 / 0.0 |
| rules | missed | 12 | 58.3 / 0.0 | 91.7 / 0.0 | 33.3 / 0.0 | 66.7 / 0.0 | 58.3 / 25.0 | 8.3 / 0.0 | 66.7 / 0.0 | 16.7 / 0.0 | 0.0 / 8.3 | 75.0 / 0.0 |
| rules | wrong | 4 | 75.0 / 0.0 | 100.0 / 0.0 | 0.0 / 25.0 | 75.0 / 25.0 | 25.0 / 75.0 | 100.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 75.0 / 25.0 | 100.0 / 0.0 |
| tfidf | missed | 6 | 16.7 / 0.0 | 100.0 / 0.0 | 16.7 / 0.0 | 66.7 / 0.0 | 33.3 / 33.3 | 0.0 / 0.0 | 100.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 100.0 / 0.0 |
| logreg | missed | 11 | 54.5 / 0.0 | 72.7 / 0.0 | 36.4 / 0.0 | 54.5 / 9.1 | 45.5 / 27.3 | 9.1 / 0.0 | 63.6 / 0.0 | 9.1 / 0.0 | 0.0 / 18.2 | 90.9 / 0.0 |
| splink | missed | 12 | 50.0 / 8.3 | 100.0 / 0.0 | 16.7 / 8.3 | 75.0 / 8.3 | 58.3 / 25.0 | 0.0 / 0.0 | 58.3 / 0.0 | 0.0 / 0.0 | 8.3 / 16.7 | 75.0 / 0.0 |

### febrl3

| Method | Error | Pairs | given_name | surname | street_number | address_1 | address_2 | suburb | postcode | state | date_of_birth | soc_sec_id |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exact | missed | 3,079 | 54.2 / 8.3 | 58.9 / 4.2 | 18.4 / 8.8 | 45.6 / 3.9 | 41.7 / 22.2 | 35.7 / 2.5 | 23.8 / 0.0 | 6.7 / 1.9 | 13.0 / 6.8 | 15.0 / 0.0 |
| rules | missed | 77 | 71.4 / 3.9 | 93.5 / 2.6 | 24.7 / 7.8 | 55.8 / 2.6 | 49.4 / 33.8 | 46.8 / 3.9 | 92.2 / 0.0 | 15.6 / 1.3 | 13.0 / 3.9 | 87.0 / 0.0 |
| rules | wrong | 8 | 100.0 / 0.0 | 100.0 / 0.0 | 0.0 / 50.0 | 87.5 / 12.5 | 25.0 / 75.0 | 87.5 / 12.5 | 0.0 / 0.0 | 0.0 / 12.5 | 75.0 / 25.0 | 100.0 / 0.0 |
| tfidf | missed | 66 | 66.7 / 7.6 | 93.9 / 3.0 | 21.2 / 6.1 | 48.5 / 1.5 | 42.4 / 39.4 | 50.0 / 4.5 | 95.5 / 0.0 | 4.5 / 0.0 | 12.1 / 1.5 | 100.0 / 0.0 |
| tfidf | wrong | 2 | 100.0 / 0.0 | 50.0 / 50.0 | 100.0 / 0.0 | 100.0 / 0.0 | 0.0 / 0.0 | 100.0 / 0.0 | 0.0 / 0.0 | 100.0 / 0.0 | 100.0 / 0.0 | 100.0 / 0.0 |
| logreg | missed | 66 | 68.2 / 6.1 | 92.4 / 3.0 | 21.2 / 7.6 | 50.0 / 1.5 | 43.9 / 37.9 | 47.0 / 4.5 | 95.5 / 0.0 | 7.6 / 0.0 | 12.1 / 1.5 | 100.0 / 0.0 |
| logreg | wrong | 9 | 100.0 / 0.0 | 22.2 / 0.0 | 0.0 / 0.0 | 100.0 / 0.0 | 88.9 / 11.1 | 100.0 / 0.0 | 77.8 / 0.0 | 0.0 / 0.0 | 100.0 / 0.0 | 100.0 / 0.0 |
| splink | missed | 64 | 68.8 / 4.7 | 93.8 / 3.1 | 21.9 / 6.2 | 50.0 / 1.6 | 45.3 / 35.9 | 46.9 / 4.7 | 98.4 / 0.0 | 4.7 / 0.0 | 12.5 / 1.6 | 100.0 / 0.0 |

### baseball

| Method | Error | Pairs | last_name | first_name | given_name | birth_date | birth_year | debut_year |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| exact | missed | 2,643 | 1.4 / 0.0 | 4.1 / 6.3 | 54.3 / 6.3 | 5.1 / 50.2 | 4.1 / 48.5 | 6.3 / 19.5 |
| exact | wrong | 27 | 0.0 / 0.0 | 3.7 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 14.8 / 44.4 |
| rules | missed | 1,180 | 2.0 / 0.0 | 27.3 / 5.6 | 33.6 / 5.6 | 10.3 / 30.1 | 9.2 / 28.3 | 41.6 / 19.4 |
| rules | wrong | 1,882 | 0.6 / 0.0 | 2.0 / 12.1 | 26.1 / 12.1 | 0.0 / 98.3 | 0.0 / 98.1 | 0.0 / 86.5 |
| tfidf | missed | 556 | 5.2 / 0.0 | 20.7 / 13.1 | 49.8 / 13.1 | 17.1 / 70.3 | 18.7 / 65.8 | 16.2 / 38.7 |
| tfidf | wrong | 1,058 | 0.1 / 0.0 | 3.6 / 2.5 | 33.5 / 2.5 | 0.3 / 95.8 | 0.0 / 95.8 | 1.0 / 94.0 |
| logreg | missed | 654 | 3.2 / 0.0 | 11.2 / 25.4 | 27.4 / 25.4 | 5.8 / 91.1 | 5.1 / 90.1 | 12.8 / 65.1 |
| logreg | wrong | 110 | 12.7 / 0.0 | 32.7 / 0.0 | 57.3 / 0.0 | 22.7 / 27.3 | 15.4 / 25.4 | 11.8 / 24.6 |
| splink | missed | 735 | 3.1 / 0.0 | 12.1 / 22.6 | 32.0 / 22.6 | 4.8 / 94.3 | 5.4 / 92.8 | 15.0 / 55.0 |
| splink | wrong | 111 | 6.3 / 0.0 | 19.8 / 0.0 | 54.0 / 0.0 | 29.7 / 10.8 | 3.6 / 10.8 | 7.2 / 56.8 |

## Not run

- febrl4 / splink+llm: not run (set ERBENCH_LLM_MODEL to run the LLM method)
- febrl3 / splink+llm: not run (set ERBENCH_LLM_MODEL to run the LLM method)
- baseball / splink+llm: not run (set ERBENCH_LLM_MODEL to run the LLM method)

## Environment

- Python 3.12.3 on Linux, 4 CPUs (Intel(R) Xeon(R) Processor @ 2.30GHz)
- Packages: pandas 2.3.3, numpy 2.5.5, scikit-learn 1.10.0, rapidfuzz 4.0.1, splink 5.0.0, duckdb 2.0.1
