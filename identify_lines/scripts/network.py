"""Audit W2024 assignments that fail the primary six-label match."""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from catalog import BASE, states


def mapping():
    z = states()
    sym = pd.read_csv(BASE+".states.bz2", sep=r"\s+", header=None, index_col=0,
                      usecols=[0, 11])[11]
    with ZipFile("data/W2024.zip") as archive:
        with archive.open("W2024/W2024_energy_levels.txt") as f:
            rows = BytesIO(b"".join(line for line in f if b"%" not in line))
            w = pd.read_csv(rows, sep=r"\s+", header=None, index_col=9)
    w = w[(w.index > 0) & ~w.index.duplicated(keep=False)]
    i = w.index.values
    # Match J and the exact permutation-inversion symmetry even if approximate
    # normal-mode labels are missing or differ. Keep such cases separate.
    ortho = (w[2]+w[4]+w[5]) % 2 == 1
    species = pd.Series(np.where(ortho, "B", "A"), index=i)
    species += np.where(ortho == (w[5] % 2 == 1), "1", "2")
    allowed = (species == sym.loc[i]) & (z["labels"][i, 3] == w[3])
    exact = np.isfinite(z["w24"][i])
    delta = w[6]-z["pok"][i]
    uncertainty = w[7].str.split("(").str[0].astype(float)
    factor = w[7].str.extract(r"\((-?\d+)x\)")[0].astype(int)
    status = np.select([~allowed, exact, z["labels"][i, 0] < 0],
                       ["incompatible", "exact", "unlabelled"], default="conflict")
    return pd.DataFrame(dict(level=i, status=status, delta=delta, n=w[8],
                             unc=uncertainty, factor=factor, symmetry=species,
                             labels=w.loc[:, :5].astype(str).agg(" ".join, axis=1)))


if __name__ == "__main__":
    m = mapping()
    print(m.groupby("status").size())
    assert not ((m.status == "incompatible") & np.isfinite(states()["w24"][m.level])).any()
    m.to_csv("network.csv", index=False, float_format="%.11g")
