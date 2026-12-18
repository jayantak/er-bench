# Datasets and licenses

No source data is stored in this repository. Each loader downloads its data from the
publisher (or reads it from an installed package) and, where the file is pinned, checks
its SHA-256 hash before use.

## Febrl (`febrl3`, `febrl4`)

- What: synthetic Australian person records made by the Febrl data generator: originals
  plus corrupted duplicates (typos, missing values, swapped fields).
- Where: shipped inside the [`recordlinkage`](https://github.com/J535D165/recordlinkage)
  Python package (BSD-3-Clause), which this project installs as a dependency.
- Cite: Peter Christen. *Febrl: a freely available record linkage system with a graphical
  user interface.* Australasian Workshop on Health Data and Knowledge Management, 2008.

## Baseball people (`baseball`)

- What: the Retrosheet biographical file (major league players, managers, coaches and
  umpires) linked to the Chadwick Baseball Bureau Persons Register.
- Where: [chadwickbureau/retrosheet](https://github.com/chadwickbureau/retrosheet)
  (`reference/biofile.csv`) and
  [chadwickbureau/register](https://github.com/chadwickbureau/register)
  (`data/people-*.csv`), both at commits pinned in `src/erbench/datasets/baseball.py`.
- Ground truth: the register's `key_retro` column. It is removed before matchers see the
  data.
- Attribution, as required:
  - The information used here was obtained free of charge from and is copyrighted by
    Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".
  - Chadwick Baseball Bureau Persons Register, made available under the Open Data
    Commons Attribution License ([ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)).

## Leipzig benchmarks (`dblp_acm`, `abt_buy`)

- What: DBLP-ACM (bibliographic records) and Abt-Buy (product offers), each with a
  published perfect mapping.
- Where: the [Database Group, Leipzig University](https://dbs.uni-leipzig.de).
- Cite: Hanna Köpcke, Andreas Thor and Erhard Rahm. *Evaluation of entity resolution
  approaches on real-world match problems.* PVLDB 3(1), 2010.
- Status: loaders written and tested on a small archive of the same shape, but not yet
  run on the real files, and the archive hashes are not pinned yet.
