"""Turn ``results/results.json`` into RESULTS.md, a chart, and the README results table.

Every number shown is read from results.json; nothing is typed in by hand.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "erbench"  # stable ids, so reruns diff cleanly
import matplotlib.pyplot as plt  # noqa: E402

README_START = "<!-- results:start -->"
README_END = "<!-- results:end -->"


def _pct(x: float) -> str:
    return f"{100 * x:.1f}"


def _secs(x: float) -> str:
    return f"{x:.2f}" if x < 10 else f"{x:.0f}"


def summary_table(results: dict) -> str:
    rows = [
        "| Dataset | Method | Precision | Recall | F1 | Cluster F1 | Seconds | Sec / 10k records |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dname, d in results["datasets"].items():
        ranked = sorted(
            ((m, r) for m, r in d["methods"].items() if "pairwise" in r),
            key=lambda kv: -kv[1]["pairwise"]["f1"],
        )
        for mname, r in ranked:
            pw = r["pairwise"]
            label = f"{mname} (supervised)" if r.get("supervised") else mname
            rows.append(
                f"| {dname} | {label} | {_pct(pw['precision'])} | {_pct(pw['recall'])} | "
                f"**{_pct(pw['f1'])}** | {_pct(r['closure_pairwise']['f1'])} | "
                f"{_secs(r['seconds'])} | {r['seconds_per_10k_records']:.3f} |"
            )
    return "\n".join(rows)


def blocking_table(results: dict) -> str:
    rows = [
        "| Dataset | Task | Records | True pairs | Candidates | Pair completeness | "
        "Reduction ratio | Blocking seconds |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dname, d in results["datasets"].items():
        b = d["blocking"]
        size = (
            f"{d['records_a']:,} × {d['records_b']:,}"
            if d["task"] == "link"
            else f"{d['records']:,}"
        )
        rows.append(
            f"| {dname} | {d['task']} | {size} | {d['true_pairs']:,} | {b['candidates']:,} | "
            f"{_pct(b['pair_completeness'])}% | {100 * b['reduction_ratio']:.4f}% | "
            f"{_secs(b['seconds'])} |"
        )
    return "\n".join(rows)


def errors_section(results: dict) -> list[str]:
    """Per dataset: for each method's test errors, the share where each field differs."""
    lines = []
    for dname, d in results["datasets"].items():
        ran = {m: r for m, r in d["methods"].items() if "errors" in r}
        if not ran:
            continue
        fields = None
        rows = []
        for mname, r in ran.items():
            for kind, label in (("false_negatives", "missed"), ("false_positives", "wrong")):
                prof = r["errors"][kind]
                if not prof["pairs"]:
                    continue
                fields = fields or list(prof["fields"])
                cells = []
                for f in fields:
                    fp = prof["fields"][f]
                    cells.append(f"{_pct(fp['different'])} / {_pct(fp['missing'])}")
                rows.append(
                    f"| {mname} | {label} | {prof['pairs']:,} | " + " | ".join(cells) + " |"
                )
        if not rows or fields is None:
            continue
        lines += [
            f"### {dname}",
            "",
            "| Method | Error | Pairs | " + " | ".join(fields) + " |",
            "|---|---|---:|" + "---:|" * len(fields),
            *rows,
            "",
        ]
    return lines


def skipped(results: dict) -> list[str]:
    out = []
    for dname, d in results["datasets"].items():
        for mname, r in d["methods"].items():
            if "skipped" in r:
                out.append(f"- {dname} / {mname}: not run ({r['skipped']})")
    return out


def chart(results: dict, path: Path) -> None:
    names = list(results["datasets"])
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.6), squeeze=False)
    for ax, dname in zip(axes[0], names, strict=True):
        d = results["datasets"][dname]
        for mname, r in d["methods"].items():
            if "pairwise" not in r:
                continue
            x = max(r["seconds_per_10k_records"], 1e-3)
            y = 100 * r["pairwise"]["f1"]
            ax.scatter([x], [y], s=36)
            ax.annotate(mname, (x, y), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax.set_xscale("log")
        ax.set_title(dname, fontsize=10)
        ax.set_xlabel("seconds per 10k records (log)", fontsize=8)
        ax.set_ylabel("test F1 (%)", fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path, format="svg", metadata={"Date": None})
    plt.close(fig)


def results_markdown(results: dict) -> str:
    env = results["environment"]
    lines = [
        "# Results",
        "",
        f"Generated {results['generated_at']} by `erbench run`; every number below is read from "
        "[`results.json`](results.json).",
        "",
        "Protocol: each dataset's records are split by a hash of their true entity, 30% dev "
        "and 70% test. Each method's decision threshold is the one that maximizes F1 on dev; "
        "all scores shown are on test. All methods score the same candidate pairs.",
        "",
        "## Accuracy and speed",
        "",
        summary_table(results),
        "",
        "![F1 against time](chart.svg)",
        "",
        "## Blocking",
        "",
        "Pair completeness is the share of true pairs that survive blocking, so it caps every "
        "method's recall. Reduction ratio is the share of all possible pairs blocking removes.",
        "",
        blocking_table(results),
        "",
    ]
    err = errors_section(results)
    if err:
        lines += [
            "## Where methods fail",
            "",
            "For each method's test errors (missed true pairs and wrong predicted pairs), each "
            "cell shows the share of those pairs where the field differs / is missing on one "
            "side. Fields that are rarely different or missing in the missed pairs are not what "
            "the method stumbles on.",
            "",
            *err,
        ]
    notes = skipped(results)
    if notes:
        lines += ["## Not run", "", *notes, ""]
    lines += [
        "## Environment",
        "",
        f"- Python {env['python']} on {env['os']}, {env['cpu_count']} CPUs ({env['cpu']})",
        "- Packages: " + ", ".join(f"{k} {v}" for k, v in env["packages"].items() if v is not None),
        "",
    ]
    return "\n".join(lines)


def update_readme(readme: Path, results: dict) -> None:
    if not readme.exists():
        return
    text = readme.read_text()
    if README_START not in text or README_END not in text:
        return
    block = f"{README_START}\n{summary_table(results)}\n{README_END}"
    pattern = re.compile(re.escape(README_START) + ".*?" + re.escape(README_END), re.S)
    readme.write_text(pattern.sub(lambda _: block, text))


def report(results_path: Path) -> None:
    results = json.loads(results_path.read_text())
    out_dir = results_path.parent
    (out_dir / "RESULTS.md").write_text(results_markdown(results))
    chart(results, out_dir / "chart.svg")
    update_readme(Path("README.md"), results)
    print(f"wrote {out_dir / 'RESULTS.md'} and {out_dir / 'chart.svg'}")
