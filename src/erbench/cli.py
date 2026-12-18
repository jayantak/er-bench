"""Command line: ``erbench run``, ``erbench report``, ``erbench fetch``, ``erbench list``."""

from __future__ import annotations

import argparse
from pathlib import Path

from erbench import datasets, methods


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="erbench", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="run methods on datasets and update results")
    p_run.add_argument("-d", "--datasets", nargs="+", default=datasets.DEFAULT)
    p_run.add_argument("-m", "--methods", nargs="+", default=methods.DEFAULT)
    p_run.add_argument("-o", "--out", type=Path, default=Path("results/results.json"))
    p_run.add_argument("--no-report", action="store_true", help="skip rewriting the report")

    p_rep = sub.add_parser("report", help="rebuild RESULTS.md, the chart and the README table")
    p_rep.add_argument("-i", "--results", type=Path, default=Path("results/results.json"))

    p_fetch = sub.add_parser("fetch", help="download and verify source data")
    p_fetch.add_argument("datasets", nargs="+")

    sub.add_parser("list", help="list datasets and methods")

    args = parser.parse_args(argv)
    if args.cmd == "list":
        print("datasets:", ", ".join(datasets.REGISTRY))
        print("methods: ", ", ".join(methods.REGISTRY))
        return 0
    if args.cmd == "fetch":
        for name in args.datasets:
            ds = datasets.load(name)
            print(f"{name}: {ds.n} records ok")
        return 0
    if args.cmd == "run":
        unknown = [m for m in args.methods if m not in methods.REGISTRY]
        if unknown:
            parser.error(f"unknown methods {unknown}; choose from {list(methods.REGISTRY)}")
        from erbench.run import run

        run(args.datasets, args.methods, args.out)
        if not args.no_report:
            from erbench.report import report

            report(args.out)
        return 0
    if args.cmd == "report":
        from erbench.report import report

        report(args.results)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
