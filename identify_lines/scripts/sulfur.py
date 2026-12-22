"""Test the H2S explanation in section 4.2.7 with the ExoMol AYT2 list."""

from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from exojax.database.exomol.api import MdbExomol
from exojax.opacity.modit.api import OpaModit

from joint import marginalize, sky_modes
from model import Order
from profiles import velocity
from telluric import VMR, column_templates, parameters
from water import strengths

BASE = "1H2-32S__AYT2"
SITES = {90: [1.98139], 110: [1.6264, 1.62739], 111: [1.6163],
         113: [1.5900, 1.592589], 114: [1.56890, 1.5699]}


def extract():
    pf = np.loadtxt(f"data/{BASE}.pf", unpack=True)
    states = pd.read_csv(f"data/{BASE}.states.bz2", sep=r"\s+", header=None, index_col=0)
    assert states.index.equals(pd.RangeIndex(1, len(states)+1))
    e, g = np.r_[0., states[1]], np.r_[0, states[2]]
    frames = []
    for path in sorted(Path("data").glob(BASE+"*.trans.bz2")):
        for d in pd.read_csv(path, sep=r"\s+", names=["u", "l", "A"], chunksize=500_000):
            u, l = d.u.values, d.l.values
            nu = e[u]-e[l]
            s = strengths(1300., d.A.values, g[u], nu, e[l], pf)
            frames.append(d.assign(nu=nu, S=s)[s >= 1.e-27])
    lines = pd.concat(frames, ignore_index=True)
    np.savez("ayt.npz", **{k: lines[k].values for k in lines})
    selected = lines[lines.S >= 1.e-24].copy()
    for key in ("u", "l"):
        selected[key+"_labels"] = states.loc[selected[key], [9, 10, 11, 3, 7, 8]].astype(
            str).agg(" ".join, axis=1).values
        selected[key+"_source"] = states.loc[selected[key], 12].values
    selected["rest"] = 1e4/selected.nu
    selected.to_csv("ayt.csv", index=False, float_format="%.11g")
    print(len(lines), len(selected))


def depth(model, lines):
    directory = Path("H2S/1H2-32S/AYT2")
    if not directory.exists():
        directory.mkdir(parents=True)
        for ext in (".pf", ".states.bz2", ".def"):
            name = BASE+ext
            (directory/name).hardlink_to(Path("data")/name)
        for b, d in lines.groupby((lines.nu//1000).astype(int)):
            name = f"{BASE}__0{b}000-0{b+1}000.trans.bz2"
            d[["u", "l", "A"]].to_csv(directory/name, index=False, header=False, sep=" ")
    step = np.log(model.grid[1]/model.grid[0])
    n = int(12./(model.grid[1]-model.grid[0]))
    x = np.arange(-n, len(model.grid)+n+len(model.grid)%2)
    grid = model.grid[0]*np.exp(x*step)
    mdb = MdbExomol(str(directory), nurange=grid[[0, -1]], local_databases=".",
                    broadf=False, broadf_download=False, engine="pytables")
    t, p = model.bg["temp"], model.bg["pressure"]
    opa = OpaModit(mdb, grid, Tarr_list=t, Parr=p)
    xs = np.asarray(opa.xsmatrix(t, p))[:, n:n+len(model.grid)]
    assert np.isfinite(xs).all() and xs.max() > 0
    return np.maximum(xs, 0.) * model.units * 1.e-6  # per ppm


def run(prefix, orders):
    lines = pd.DataFrame(dict(np.load("data/ayt.npz")))
    centers = np.concatenate(list(SITES.values()))
    params = [parameters(name, np.load("data/hitran/standard_atmosphere.npz")) for name in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as z:
        bvc = np.loadtxt(z.open("each_epoch_spectra/BVCs.txt"))
    rows, samples = [], []
    for m in orders:
        for c in "AB":
            model = Order(c, m, centers)
            tau = depth(model, lines)
            ppm = np.arange(0, 101, 5)
            responses = np.column_stack([model.response(x*tau) for x in ppm])
            for t in SITES[m]:
                core = model.mask(t)
                transmission, nuisance = sky_modes(model, t, *column_templates(t, params), bvc)
                for mode, mask in [("marginal", core), ("clear", core & (transmission >= .85))]:
                    if mask.sum() < 8:
                        continue
                    trans = marginalize(model, mask, nuisance)
                    g = trans(responses)
                    def gain(ref):
                        return np.sum(g*(2*trans(model.y-ref)[:, None]-g), axis=0)
                    rows.append(pd.DataFrame(dict(component=c, order=m, target=t, mode=mode,
                        ppm=ppm, pixels=mask.sum(), fixed=gain(model.ref), direct=gain(model.direct),
                        sensitivity=np.linalg.norm(g, axis=0), depression=-responses[mask].min(0))))
                samples.append(pd.DataFrame(dict(component=c, order=m, target=t,
                    v=velocity(model.wave, t, model.rv)[core], residual=(model.y-model.ref)[core],
                    sigma=model.sigma[core], transmission=transmission[core],
                    **{f"ppm{x}": r[core] for x, r in zip(ppm, responses.T)})))
            print(m, c, flush=True)
        for tag, frames in [("scores", rows), ("samples", samples)]:
            pd.concat(frames).to_csv(prefix+"_"+tag+".csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        extract()
    else:
        run(sys.argv[1], list(map(int, sys.argv[2:])))
