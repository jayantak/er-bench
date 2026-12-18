import io
import zipfile

import numpy as np
import pytest

from erbench.blocking import candidates
from erbench.datasets.leipzig import SPECS, load_archive


def test_febrl4_shape_and_truth():
    from erbench.datasets.febrl import febrl4

    ds = febrl4()
    assert (ds.n_a, ds.n - ds.n_a) == (5000, 5000)
    assert len(ds.truth_pairs()) == 5000


def test_febrl3_shape_and_truth():
    from erbench.datasets.febrl import febrl3

    ds = febrl3()
    assert ds.n == 5000
    assert len(ds.truth_pairs()) == 6538
    assert ds.records.groupby("entity").size().max() == 6


def test_leipzig_loader_on_small_archive(tmp_path):
    path = tmp_path / "DBLP-ACM.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "DBLP2.csv",
            "id,title,authors,venue,year\n"
            'd1,"Fast Joins in Databases","A. Smith",VLDB,1999\n'
            'd2,"Query Optimizers","B. Jones",SIGMOD,2001\n',
        )
        zf.writestr(
            "ACM.csv",
            "id,title,authors,venue,year\n"
            '1,"Fast joins in databases","Alice Smith","Very Large Data Bases",1999\n'
            '2,"Something else","C. Brown",TODS,2002\n',
        )
        zf.writestr("DBLP-ACM_perfectMapping.csv", "idDBLP,idACM\nd1,1\n")
    ds = load_archive(SPECS["dblp_acm"], path)
    assert ds.n_a == 2 and ds.n == 4
    assert len(ds.truth_pairs()) == 1
    cand = candidates(ds)
    assert np.isin(ds.truth_pairs(), cand.codes).all()


def test_leipzig_loader_rejects_ambiguous_archive(tmp_path):
    path = tmp_path / "Abt-Buy.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Buy.csv", "id,name\n1,x\n")
        zf.writestr("abt_buy_perfectMapping.csv", "idAbt,idBuy\n")
    path.write_bytes(buf.getvalue())
    with pytest.raises(ValueError):
        load_archive(SPECS["abt_buy"], path)
