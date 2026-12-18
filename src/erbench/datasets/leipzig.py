"""Leipzig benchmark datasets (Köpcke, Thor and Rahm, 2010): DBLP-ACM and Abt-Buy.

Downloaded from the Database Group at Leipzig University on first use. Each archive holds
two CSV tables and a ``*perfectMapping*`` CSV with the true matching id pairs.

Status: the loader is written and unit-tested against a small archive of the same shape,
but has not yet been run against the real downloads. The archive checksums are not
pinned yet; the first download prints them so they can be added here.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from erbench.data import Dataset, Field
from erbench.fetch import Remote, fetch
from erbench.normalize import clean_series, first_token, soundex

BASE_URL = "https://dbs.uni-leipzig.de/files/datasets"
LICENSE = "Published for research use by the Database Group, Leipzig University"


@dataclass(frozen=True)
class Spec:
    name: str
    archive: str
    table_a: str  # file name prefix, case-insensitive
    table_b: str
    fields: tuple[Field, ...]
    description: str


SPECS = {
    "dblp_acm": Spec(
        "dblp_acm",
        "DBLP-ACM.zip",
        "dblp",
        "acm",
        (
            Field("title", "text"),
            Field("authors", "text"),
            Field("venue", "text"),
            Field("year", "year"),
        ),
        "Link bibliographic records for computer science papers between DBLP and the ACM "
        "Digital Library.",
    ),
    "abt_buy": Spec(
        "abt_buy",
        "Abt-Buy.zip",
        "abt",
        "buy",
        (Field("name", "text"), Field("description", "text"), Field("price", "code")),
        "Link consumer electronics product offers between the Abt.com and Buy.com shops.",
    ),
}


def _read_csv(zf: zipfile.ZipFile, member: str) -> pd.DataFrame:
    raw = zf.read(member)
    for enc in ("utf-8", "latin-1"):
        try:
            return pd.read_csv(pd.io.common.BytesIO(raw), dtype=str, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"cannot decode {member}")


def _find(members: list[str], prefix: str) -> str:
    hits = [
        m
        for m in members
        if Path(m).name.lower().startswith(prefix)
        and m.lower().endswith(".csv")
        and "mapping" not in m.lower()
    ]
    if len(hits) != 1:
        raise ValueError(f"expected one table starting with {prefix!r}, found {hits}")
    return hits[0]


def _components(pairs: list[tuple[str, str]]) -> dict[str, str]:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return {x: find(x) for x in parent}


def load_archive(spec: Spec, path: Path) -> Dataset:
    with zipfile.ZipFile(path) as zf:
        members = zf.namelist()
        a = _read_csv(zf, _find(members, spec.table_a))
        b = _read_csv(zf, _find(members, spec.table_b))
        mapping_name = next(m for m in members if "perfectmapping" in m.lower())
        mapping = _read_csv(zf, mapping_name)
    a.columns = [c.strip().lower() for c in a.columns]
    b.columns = [c.strip().lower() for c in b.columns]
    rid_a = "a:" + a["id"].str.strip()
    rid_b = "b:" + b["id"].str.strip()
    col_a, col_b = mapping.columns[:2]
    pairs = list(
        zip("a:" + mapping[col_a].str.strip(), "b:" + mapping[col_b].str.strip(), strict=True)
    )
    entity_of = _components(pairs)

    def frame(df: pd.DataFrame, rid: pd.Series, source: str) -> pd.DataFrame:
        out = pd.DataFrame({"rid": rid, "source": source})
        out["entity"] = rid.map(entity_of).fillna(rid)
        for f in spec.fields:
            col = df[f.name] if f.name in df.columns else pd.Series("", index=df.index)
            out[f.name] = clean_series(col)
        return out

    records = pd.concat([frame(a, rid_a, "a"), frame(b, rid_b, "b")], ignore_index=True)
    text = records[spec.fields[0].name]
    tokens = text.str.split(" ")
    records["blk_first_token"] = text.map(first_token)
    records["blk_sx_second_token"] = tokens.map(lambda t: soundex(t[1]) if len(t) > 1 else "")
    records["blk_last_token"] = tokens.map(lambda t: t[-1] if t and t[-1] else "")
    return Dataset(
        name=spec.name,
        task="link",
        records=records,
        fields=list(spec.fields),
        blocking_keys=["blk_first_token", "blk_sx_second_token", "blk_last_token"],
        description=spec.description,
        source=f"{BASE_URL}/{spec.archive}",
        license=LICENSE,
        exact_fields=[spec.fields[0].name],
    )


def load(name: str) -> Dataset:
    spec = SPECS[name]
    path = fetch(Remote(f"{BASE_URL}/{spec.archive}", None, spec.archive), "leipzig")
    return load_archive(spec, path)
