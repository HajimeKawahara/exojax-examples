"""Attach line parameters and define validation windows before fitting spectra."""

from functools import cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from check_atlas import C
from water import BASE, strengths

CO = "data/12C-16O__Li2015"


@cache
def states():
    return dict(np.load("data/levels.npz"))


@cache
def partition(base):
    return np.loadtxt(base + ".pf", unpack=True)


def water(block, cutoff=0.):
    z = states()
    u, l, a = np.load(f"data/water{block}.npz").values()
    e, w = z["pok"], z["w24"]
    nu = e[u] - e[l]
    s = strengths(1500., a, z["g"][u], nu, e[l], partition(BASE))
    keep = s >= cutoff
    u, l, a, nu, s = [x[keep] for x in (u, l, a, nu, s)]
    return pd.DataFrame(dict(u=u, l=l, A=a, nu=nu, g=z["g"][u], el=e[l],
                             ju=z["labels"][u, 3], jl=z["labels"][l, 3],
                             S=s, du=w[u] - e[u], dl=w[l] - e[l],
                             error=np.hypot(z["werr"][u], z["werr"][l]),
                             degree=np.minimum(z["nlab"][u], z["nlab"][l])))


@cache
def carbon_monoxide():
    e, g, j = np.loadtxt(CO + ".states.bz2", usecols=[1, 2, 3], unpack=True)
    u, l, a, nu = np.loadtxt(CO + ".trans.bz2", unpack=True)
    u, l = u.astype(int), l.astype(int)
    s = strengths(1500., a, g[u-1], nu, e[l-1], partition(CO))
    return pd.DataFrame(dict(u=u, l=l, A=a, nu=nu, g=g[u-1], el=e[l-1],
                             ju=j[u-1].astype(int), jl=j[l-1].astype(int), S=s))


def secure(lines):
    """Require two or more incident laboratory assignments at both endpoints."""
    return (lines.degree >= 2) & (lines.error <= .05)


def select(targets, lines):
    """Compute the laboratory predictions and controls without astronomical flux."""
    labels = states()["labels"]
    groups = []
    for rest in targets:
        v0 = C * (1e4 / lines.nu / rest - 1)
        v1 = C * (1e4 / (lines.nu + lines.du - lines.dl) / rest - 1)
        mask = ((abs(v0) <= 55) | (abs(v1) <= 55)) & (lines.S >= 2e-24)
        sub = lines[mask].copy()
        sub["target"] = rest
        sub["v0"], sub["v1"] = v0[mask], v1[mask]
        sub["test"] = secure(sub) & (abs(sub.du - sub.dl) >= .03)
        sub["upper"] = [" ".join(map(str, labels[i])) for i in sub.u]
        sub["lower"] = [" ".join(map(str, labels[i])) for i in sub.l]
        groups.append(sub.sort_values("S", ascending=False))
    return pd.concat(groups)


if __name__ == "__main__":
    prefix = sys.argv[1]
    targets = np.array(sys.argv[2:], dtype=float)
    blocks = [int(p.stem[5:]) for p in sorted(Path("data").glob("water[0-9]*.npz"))]
    lines = pd.concat([water(b, 1.e-24) for b in blocks], ignore_index=True)
    catalog = select(targets, lines)
    tests = catalog[catalog.test]
    ids = np.r_[tests.u[abs(tests.du) >= .015], tests.l[abs(tests.dl) >= .015]]
    other = lines[lines.u.isin(ids) | lines.l.isin(ids)].copy()
    other["rest"] = 1e4 / other.nu
    other["separate"] = np.min(abs(C * (other.rest.values[:, None] / targets - 1)), axis=1) > 100
    for df, suffix in [(catalog, "lines"), (other, "linked")]:
        df.to_csv(f"{prefix}_{suffix}.csv", float_format="%.10g", index=False)
