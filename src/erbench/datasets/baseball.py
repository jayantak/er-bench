"""Baseball people: link Retrosheet biographical records to the Chadwick Register.

* Source a: the Retrosheet biographical file (``reference/biofile.csv`` in Chadwick
  Baseball Bureau's ``retrosheet`` repository), about 27,000 people who played, managed,
  coached or umpired in the major leagues.
* Source b: the Chadwick Baseball Bureau Persons Register (``data/people-*.csv``), about
  528,000 people across professional, college and other leagues.

Ground truth comes from the register's ``key_retro`` column, which records each person's
Retrosheet id. Matchers never see any id column: they get names, birth dates and the
first year the person appeared in the majors. Retrosheet people whose id is not in the
register have no match and count as true non-matches.

Both files are downloaded from GitHub at pinned commits and verified by SHA-256; nothing
is redistributed here.

Attribution, as both sources require:

* The information used here was obtained free of charge from and is copyrighted by
  Retrosheet. Interested parties may contact Retrosheet at "www.retrosheet.org".
* Chadwick Baseball Bureau Persons Register, made available under the Open Data Commons
  Attribution License (ODC-By 1.0).
"""

from __future__ import annotations

import pandas as pd

from erbench.data import Dataset, Field
from erbench.fetch import Remote, fetch
from erbench.normalize import clean_series, first_token, soundex

REGISTER_COMMIT = "836c6e8ad3904d175a6efa858eccc54a59bb8b53"
RETROSHEET_COMMIT = "96130713c01dcd970e8aa9acf8d9e204ca199c8c"

_REGISTER_SHA256 = {
    "0": "e8836c40889a5ed598c38768ea89a3bee48cce1ce60f9b65f6e5c3faae8fce96",
    "1": "0980bde52cc8250de13b4494306f3bfc03f8c31c9c9ec932a51ee85b7f54232d",
    "2": "84f7ba43f41935159ae3cbc4ef6bf65e595aecd8f2e49ca081d570a00431c875",
    "3": "e784bd70ef7c89f5864d2dac1a847b8f2bffbaea792de2eb83f5a40884e437b6",
    "4": "654cc9346656cc5801a661d928f5e46247f75816ad91c4d627b49a3582002dfa",
    "5": "4ea551119893908d057b60cd30e1ac789bff32bb5ceef5dd9879797fa54db39b",
    "6": "5808e9cb345cb1f45ab830141feb69b801e06f6902ab5472cfcf9a7a97baeb0c",
    "7": "37fd5d0eae133369523597aadd65b28daab2b2497f833e3c90d345f55d1b12ea",
    "8": "229bfd7d130350beb7eaf56ef485f9c164e18bd325917836c86aa219b137a9a8",
    "9": "47d2e4b0e325af949a8db5c93b0d40101ee004800c938507b13519d000d63579",
    "a": "11273c3ccf690b01430ea94e48cd4c8a5ab496e16b1a5213506d6ecbbbece890",
    "b": "7d70e52787209621f5209e3da989e0d398d0467d4a68c4a84e42322334540821",
    "c": "180aed099ccfb23fa8a70da5698bc25470392b28f8c01113687e09d2e6877543",
    "d": "9ee6d5371b3e3228c584af599cf977ecfe77a252ac7d66dd9ef8d4a1824e3451",
    "e": "7dec37e6c5a9a9569f98204bfc41b41d19b19f704484fba193be5877b2798b7d",
    "f": "e83fbf90393a94c66ac6969db70bb40fcb50b5fa423b20b87149e3953c860803",
}
_BIOFILE_SHA256 = "e4ab7a07045339d26905651ec8c5f4d85f5745262e3c1d9fbe75f4a8b8818652"

FIELDS = [
    Field("last_name", "name"),
    Field("first_name", "name"),
    Field("given_name", "name"),
    Field("birth_date", "date"),
    Field("birth_year", "year"),
    Field("debut_year", "year"),
]


def register_remotes() -> list[Remote]:
    base = f"https://raw.githubusercontent.com/chadwickbureau/register/{REGISTER_COMMIT}/data"
    return [
        Remote(f"{base}/people-{k}.csv", sha, f"people-{k}.csv")
        for k, sha in _REGISTER_SHA256.items()
    ]


def biofile_remote() -> Remote:
    return Remote(
        f"https://raw.githubusercontent.com/chadwickbureau/retrosheet/{RETROSHEET_COMMIT}"
        "/reference/biofile.csv",
        _BIOFILE_SHA256,
        "biofile.csv",
    )


def _year(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("Int64")


def _fmt_year(series: pd.Series) -> pd.Series:
    return series.astype("string").fillna("")


def _from_retrosheet(bio: pd.DataFrame, retro_to_person: dict[str, str]) -> pd.DataFrame:
    birth = pd.to_datetime(bio["BIRTHDATE"], format="%m/%d/%Y", errors="coerce")
    debut_cols = ["PLAY.DEBUT", "MGR.DEBUT", "COACH.DEBUT", "UMP.DEBUT"]
    debuts = pd.concat(
        [pd.to_datetime(bio[c], format="%m/%d/%Y", errors="coerce").dt.year for c in debut_cols],
        axis=1,
    ).min(axis=1)
    given = clean_series(bio["FIRST"])
    nick = clean_series(bio["NICKNAME"])
    out = pd.DataFrame(
        {
            "rid": "retro:" + bio["PLAYERID"],
            "source": "a",
            "entity": bio["PLAYERID"].map(retro_to_person).fillna("retro:" + bio["PLAYERID"]),
            "last_name": clean_series(bio["LAST"]),
            "first_name": nick.where(nick != "", given.map(first_token)),
            "given_name": given,
            "birth_date": birth.dt.strftime("%Y%m%d").fillna(""),
            "birth_year": _fmt_year(_year(birth.dt.year)),
            "debut_year": _fmt_year(_year(debuts)),
        }
    )
    return out


def _from_register(reg: pd.DataFrame) -> pd.DataFrame:
    y, m, d = _year(reg["birth_year"]), _year(reg["birth_month"]), _year(reg["birth_day"])
    full = y.notna() & m.notna() & d.notna()
    birth_date = pd.Series("", index=reg.index)
    birth_date[full] = (
        y[full].astype(str) + m[full].astype(str).str.zfill(2) + d[full].astype(str).str.zfill(2)
    )
    debut = pd.concat(
        [_year(reg[c]) for c in ["mlb_played_first", "mlb_managed_first", "mlb_umpired_first"]],
        axis=1,
    ).min(axis=1)
    return pd.DataFrame(
        {
            "rid": "reg:" + reg["key_person"],
            "source": "b",
            "entity": reg["key_person"],
            "last_name": clean_series(reg["name_last"]),
            "first_name": clean_series(reg["name_first"]),
            "given_name": clean_series(reg["name_given"]),
            "birth_date": birth_date,
            "birth_year": _fmt_year(y),
            "debut_year": _fmt_year(_year(debut)),
        }
    )


def _add_blocking(df: pd.DataFrame) -> pd.DataFrame:
    sx_last = df["last_name"].map(soundex)

    def key(*parts: pd.Series) -> pd.Series:
        out = parts[0].astype(str)
        for p in parts[1:]:
            out = out + "|" + p.astype(str)
        # A key with any empty part is no key at all.
        empty = pd.concat([p.astype(str) == "" for p in parts], axis=1).any(axis=1)
        return out.where(~empty, "")

    df["blk_sx_last_yob"] = key(sx_last, df["birth_year"])
    df["blk_last_first"] = key(df["last_name"], df["first_name"])
    df["blk_sx_last_debut"] = key(sx_last, df["debut_year"])
    df["blk_last_given"] = key(df["last_name"], df["given_name"])
    return df


def baseball() -> Dataset:
    reg = pd.concat(
        [pd.read_csv(fetch(r, "baseball"), dtype=str) for r in register_remotes()],
        ignore_index=True,
    )
    bio = pd.read_csv(fetch(biofile_remote(), "baseball"), dtype=str)
    retro_to_person = (
        reg.dropna(subset=["key_retro"]).set_index("key_retro")["key_person"].to_dict()
    )
    records = pd.concat([_from_retrosheet(bio, retro_to_person), _from_register(reg)])
    records = _add_blocking(records.reset_index(drop=True))
    return Dataset(
        name="baseball",
        task="link",
        records=records,
        fields=FIELDS,
        blocking_keys=["blk_sx_last_yob", "blk_last_first", "blk_sx_last_debut", "blk_last_given"],
        description="Link about 27,000 Retrosheet biographical records to the 528,000-person "
        "Chadwick Register using names, birth dates and debut years.",
        source="Retrosheet biofile and Chadwick Baseball Bureau Persons Register, pinned commits",
        license="Retrosheet notice (free use with attribution); register ODC-By 1.0",
        exact_fields=["last_name", "given_name", "birth_date"],
    )
