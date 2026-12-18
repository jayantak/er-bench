import pandas as pd
import pytest

from erbench.data import Dataset, Field


def make_dataset(task: str = "link") -> Dataset:
    """Six people; source b holds variants of three of them plus one stranger."""
    a = [
        ("a1", "e1", "john", "smith", "19800101"),
        ("a2", "e2", "mary", "jones", "19750505"),
        ("a3", "e3", "peter", "brown", "19601212"),
    ]
    b = [
        ("b1", "e1", "jon", "smith", "19800101"),
        ("b2", "e2", "mary", "jones", "19750505"),
        ("b3", "e9", "paul", "brown", "19990909"),
    ]
    rows = [(rid, "a", e, g, s, d) for rid, e, g, s, d in a]
    rows += [(rid, "b" if task == "link" else "a", e, g, s, d) for rid, e, g, s, d in b]
    df = pd.DataFrame(rows, columns=["rid", "source", "entity", "given", "surname", "dob"])
    df["blk_surname"] = df["surname"]
    return Dataset(
        name="toy",
        task=task,
        records=df,
        fields=[Field("given", "name"), Field("surname", "name"), Field("dob", "date")],
        blocking_keys=["blk_surname"],
        description="toy",
        source="tests",
        license="n/a",
        exact_fields=["given", "surname", "dob"],
    )


@pytest.fixture
def toy_link() -> Dataset:
    return make_dataset("link")


@pytest.fixture
def toy_dedup() -> Dataset:
    return make_dataset("dedup")
