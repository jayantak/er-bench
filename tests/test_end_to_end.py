import json

import pytest

from erbench.report import README_END, README_START, report
from erbench.run import run


def test_run_and_report_on_febrl4(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "README.md").write_text(f"intro\n{README_START}\nold\n{README_END}\nend\n")
    out = tmp_path / "results" / "results.json"
    run(["febrl4"], ["exact", "rules", "splink+llm"], out)
    data = json.loads(out.read_text())
    m = data["datasets"]["febrl4"]["methods"]
    assert m["rules"]["pairwise"]["f1"] > 0.9
    assert m["exact"]["threshold"] == 1.0
    assert "skipped" in m["splink+llm"]
    report(out)
    readme = (tmp_path / "README.md").read_text()
    assert "| febrl4 | rules |" in readme and "old" not in readme
    assert (tmp_path / "results" / "chart.svg").exists()
    assert "not run" in (tmp_path / "results" / "RESULTS.md").read_text()


def test_splink_on_febrl4(tmp_path, monkeypatch):
    pytest.importorskip("splink")
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "r.json"
    run(["febrl4"], ["splink"], out)
    f1 = json.loads(out.read_text())["datasets"]["febrl4"]["methods"]["splink"]["pairwise"]["f1"]
    assert f1 > 0.9
