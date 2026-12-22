"""Prepare state-indexed hot-water transitions for paired opacity calculations."""

from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from exojax.database.core.broadening import line_strength_from_Einstein_coeff
from exojax.database.core.line_strength import line_strength_numpy

BASE = "data/1H2-16O__POKAZATEL"


def levels():
    def read(suffix, columns):
        return pd.read_csv(BASE + suffix + ".states.bz2", sep=r"\s+", header=None,
                           index_col=0, usecols=columns)

    now = read("", [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13])
    old = read("__20180425", [0, 1, 2, 3])
    assert now.index.equals(pd.RangeIndex(1, len(now) + 1))
    assert now[[2, 3]].equals(old[[2, 3]])
    labels = now[[8, 9, 10, 3, 6, 7]].fillna(-1).astype(int)
    with ZipFile("data/W2024.zip") as archive:
        with archive.open("W2024/W2024_energy_levels.txt") as f:
            rows = BytesIO(b"".join(line for line in f if b"%" not in line))
            w = pd.read_csv(rows, sep=r"\s+", header=None, index_col=9)
    w = w[(w.index > 0) & ~w.index.duplicated(keep=False)]
    match = (labels.loc[w.index].values == w.loc[:, :5].values).all(axis=1)
    w = w[match]
    data = dict(pok=now[1], original=old[1], calc=now[12], g=now[2],
                marvel=now[13].eq("Ma"), unc=now[4],
                w24=w[6].reindex(now.index), nlab=w[8].reindex(now.index),
                werr=w[7].str.split("(").str[0].astype(float).reindex(now.index))
    # Keep IDs one-based so they can be used directly as array indices.
    np.savez_compressed("levels.npz", labels=np.pad(labels.values, ((1, 0), (0, 0))),
                        **{k: np.r_[0, v.values] for k, v in data.items()})
    print("states,marvel,energy_changed,w24_matched,w24_label_conflict,w24_gt_0.1")
    print(len(now), now[13].eq("Ma").sum(), (old[1] != now[1]).sum(),
          len(w), (~match).sum(), (abs(w[6] - now.loc[w.index, 1]) > .1).sum(), sep=",")


def strengths(temp, A, g, nu, energy, pf):
    q = np.interp([296., temp], *pf)
    s0 = line_strength_from_Einstein_coeff(A, g, nu, energy, q[0])
    return line_strength_numpy(temp, s0, nu, energy, q[1] / q[0])


def extract(block):
    states = np.load("data/levels.npz")
    e, g = states["pok"], states["g"]
    pf = np.loadtxt(BASE + ".pf", unpack=True)
    raw, = Path("data").rglob(f"*POKAZATEL__{block*100:05d}-{(block+1)*100:05d}.trans.bz2")
    kept = []
    total = 0
    sums = np.zeros((2, 2))
    for chunk in pd.read_csv(raw, sep=r"\s+", names=["u", "l", "A"], chunksize=500_000):
        u, l = chunk.u.values, chunk.l.values
        nu = e[u] - e[l]
        s = np.array([strengths(t, chunk.A.values, g[u], nu, e[l], pf)
                      for t in (1100, 1800)])
        use = s.max(axis=0) >= 1e-28
        sums += [s.sum(axis=1), s[:, ~use].sum(axis=1)]
        kept.append(chunk[use])
        total += len(chunk)
    lines = pd.concat(kept)
    np.savez(f"water{block}.npz", **{k: lines[k].values for k in lines})
    print(block, total, len(lines), *(sums[1] / sums[0]), sep=",", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["levels"]:
        levels()
    else:
        print("block,total,kept,dropped_1100,dropped_1800")
        for block in sys.argv[1:]:
            extract(int(block))
