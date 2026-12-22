"""Check the 289313 handoff and separate adopted energies from reference frequencies."""

import bz2
import hashlib
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order

from catalog import states, water


def reference_terms(lines, energies):
    # Column 4 is a diagnostic only. Reconstruct its internally consistent
    # differences along a tree, then check every edge, including all cycles.
    size = energies.index.max()+1
    graph = coo_matrix((lines.nu4, (lines.l, lines.u)), shape=(size, size)).tocsr()
    assert graph.nnz == len(lines)
    graph = graph-graph.T
    e = np.full(size, np.nan)
    for root in (1, 3401):
        nodes, parent = breadth_first_order(graph, root)
        assert np.isnan(e[nodes]).all()
        e[root] = energies[root]
        step = graph[parent[nodes[1:]], nodes[1:]].A1
        for i, delta in zip(nodes[1:], step):
            e[i] = e[parent[i]]+delta
    error = np.abs(e[lines.u]-e[lines.l]-lines.nu4)
    assert np.isfinite(error).all() and error.max() < 5.e-6
    print(len(lines), np.isfinite(e).sum(), error.max(), flush=True)
    return e


def match():
    base = "data/1H2-16O__UCLH2O296."
    ucl = pd.read_csv(base+"states.bz2", sep=r"\s+", header=None, index_col=0)
    trans = pd.read_csv(base+"trans.bz2", sep=r"\s+", names=["u", "l", "A", "nu4"])
    ref = reference_terms(trans, ucl[1])
    tab = ucl[ucl[11] == "Ma"]
    labels = tab[[6, 7, 8, 3, 9, 10]].astype(str).agg(" ".join, axis=1)
    lookup = pd.DataFrame(dict(ucl=tab.index, labels=labels, symmetry=tab[5],
                               adopted=tab[1], reference=ref[tab.index]))
    lookup = lookup.drop_duplicates(["labels", "symmetry"], keep=False)
    net = pd.read_csv("mceg/evidence/network.csv")
    d = net.merge(lookup, on=["labels", "symmetry"], validate="one_to_one").set_index("level")
    pok = states()["pok"][d.index]
    d = d.assign(adopted_delta=d.adopted-pok, reference_delta=d.reference-pok)
    # One release-specific ID per label. Keep POKAZATEL label conflicts visible.
    print(len(d), d.reference.notna().sum(), np.sum(abs(d.adopted_delta-d.delta) > 1.e-5))
    return d, trans.set_index(["u", "l"])


def check(d, trans):
    for block, lower, partner, target in [(55, 258019, 305605, 5596.917008),
                                          (48, 307738, 375605, 4867.496869)]:
        raw, = Path("data").glob(f"*POKAZATEL__0{block}00-*.trans.bz2")
        with bz2.open(raw) as stream:
            row, = (r.split() for r in stream if b"289313" in r and
                    r.split()[:2] == [b"289313", str(lower).encode()])
        assert len(row) == 3
        lines = water(block)
        selected = lines[(lines.u == 289313) & (lines.l == lower)]
        assert len(selected) == 1 and float(row[2]) == selected.A.item()
        a, b = d.loc[289313], d.loc[lower]
        assert a.ucl == 349405 and b.ucl == partner
        np.testing.assert_allclose(a.adopted-b.adopted, target, atol=1.e-6, rtol=0.)
        key = (349405, partner)
        if block == 55:
            assert trans.loc[key, "nu4"] == 5596.943109
        else:
            assert key not in trans.index
        print(lower, len(row), selected.nu.item(), target, key in trans.index, flush=True)


if __name__ == "__main__":
    note = Path("notes/w2024_289313.md").read_text()
    hashes = re.findall(r"^([a-f0-9]{64})  (\S+)$", note, re.M)
    assert len(hashes) == 4
    for digest, name in hashes:
        with (Path("data")/name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    mapping, transitions = match()
    check(mapping, transitions)
    mapping[["status", "ucl", "adopted_delta", "reference_delta"]].to_csv(
        "ucl.csv", float_format="%.11g")
