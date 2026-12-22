"""Use the RADIS record definition to read selected HITRAN/HITEMP columns."""

import bz2
from functools import cache

import numpy as np
import pandas as pd
from radis.api.hitranapi import columns_2004
from radis.levels.partfunc import PartFuncTIPS

from exojax.database.core.line_strength import line_strength_numpy

DTYPE = np.dtype([(k, v[0]) for k, v in columns_2004.items()] + [("end", "S1")])


def records(raw):
    assert (raw["end"] == b"\n").all()
    return pd.DataFrame({key: raw[key].astype(columns_2004[key][1])
                         for key in list(columns_2004)[:10]})


@cache
def partition(molecule, isotope):
    return PartFuncTIPS(int(molecule), int(isotope))


def strength(df, t):
    q = np.empty(len(df))
    for (m, i), idx in df.groupby(["id", "iso"]).indices.items():
        func = partition(m, i)
        q[idx] = func.at(T=t)/func.at(T=296.)
    return line_strength_numpy(t, df["int"].values, df.wav.values, df.El.values, q)


if __name__ == "__main__":
    frames = []
    total = 0
    with bz2.open("data/06_HITEMP2020.par.bz2") as file:
        while buffer := file.read(DTYPE.itemsize*500_000):
            raw = np.frombuffer(buffer, DTYPE)
            nu = raw["wav"].astype(float)
            use = (nu >= 4050) & (nu <= 6800)
            if not use.any():
                continue
            subset = records(raw[use])
            s = np.maximum(strength(subset, 1100.), strength(subset, 1700.))
            frames.append(subset[s >= 1e-26])
            total += len(subset)
    lines = pd.concat(frames, ignore_index=True)
    np.savez("methane.npz", **{k: lines[k].values for k in lines})
    print(total, len(lines), lines.iso.value_counts().to_dict())
