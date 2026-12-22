"""Check independent calculated strengths and trace W2024 measurements."""

from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from catalog import BASE, partition, states, strengths


def bt2(block):
    levels = pd.read_csv("data/1H2-16O__BT2.states.bz2", sep=r"\s+", header=None,
                         index_col=0, na_values="*")
    assert levels.index.equals(pd.RangeIndex(1, len(levels)+1))
    e, g = [np.r_[0., levels[i]] for i in [1, 2]]
    labels = levels[[10, 11, 12, 3, 13, 14]].dropna().astype(int)
    labels = labels[~labels.duplicated(keep=False)]
    z = states()
    pok = pd.DataFrame(z["labels"][1:], columns=labels.columns, index=np.arange(1, len(z["pok"])))
    pok = pok[~pok.duplicated(keep=False)]
    paired = labels.reset_index().merge(pok.reset_index(), on=list(labels.columns))
    mapping = np.zeros(len(e), dtype=int)
    mapping[paired[0]] = paired["index"]
    reliable = (abs(z["pok"][mapping]-e) < 5.) & (z["g"][mapping] == g)
    mapping[~reliable] = 0
    results = []
    file, = Path("data").glob(f"*BT2__{block}-*.trans.bz2")
    for chunk in pd.read_csv(file, sep=r"\s+", names=["u", "l", "A"], chunksize=500_000):
        u, l = chunk.u.values, chunk.l.values
        keep = (mapping[u] != 0) & (mapping[l] != 0)
        u, l = u[keep], l[keep]
        a = chunk.A.values[keep]
        nu = e[u]-e[l]
        # A common partition function isolates differences between line lists.
        s = strengths(1500., a, g[u], nu, e[l], partition(BASE))
        w = s > 1e-26
        results.append(pd.DataFrame(dict(u=mapping[u[w]], l=mapping[l[w]],
                                         bt2_nu=nu[w], bt2_A=a[w])))
    lines = pd.concat(results, ignore_index=True)
    lines.to_csv(f"bt2{block}.dat", index=False)
    print(block, len(paired), np.count_nonzero(mapping), len(lines))


def laboratory():
    z = states()
    matched = {tuple(z["labels"][j]): j for j in np.flatnonzero(np.isfinite(z["w24"])) if j}
    rows = []
    with ZipFile("data/W2024.zip") as archive:
        with archive.open("W2024/W2024_segments.txt") as f:
            segments = {t[0] for line in f if b"%" not in line
                        and len(t := line.split()) == 2 and t[1] == b"cm-1"}
        with archive.open("W2024/W2024_transitions.txt") as f:
            for line in f:
                t = line.split()
                if len(t) < 16 or b"%" in line or t[15].split(b".")[0] not in segments:
                    continue
                u, l = [matched.get(tuple(map(int, t[i:i+6]))) for i in (3, 9)]
                if u and l:
                    rows.append((u, l, float(t[0]), float(t[2]), t[15].decode()))
    measurements = pd.DataFrame(rows, columns=["u", "l", "signed_nu", "unc", "source"])
    measurements.to_csv("laboratory.dat", index=False)
    print("Signed W2024 entries", len(measurements))


def review():
    tests = pd.read_csv("mceg/evidence/pilot_lines.csv")
    calc = pd.read_csv("data/bt205500.dat")
    measured = pd.read_csv("data/laboratory.dat")
    table = tests.merge(calc, how="left", on=["u", "l"]).merge(
        measured, how="left", on=["u", "l"])
    table["updated"] = table.nu + table.du - table.dl
    table["A_ratio"] = table.bt2_A/table.A
    columns = ["target", "u", "l", "nu", "updated", "error", "signed_nu", "unc",
               "source", "bt2_nu", "A_ratio"]
    table[columns].to_csv("reference.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    if sys.argv[1] == "lab":
        laboratory()
    elif sys.argv[1] == "review":
        review()
    else:
        bt2(sys.argv[1])
