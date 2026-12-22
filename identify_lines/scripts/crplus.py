"""Predict CRIRES+ cores from off-target ExoJAX fits at common R = 40000."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from exojax.postproc.spin_rotation import convolve_rigid_rotation
from exojax.utils.information import orthramp_gaussian

from alternatives import change
from anchors import groups, predict
from catalog import states
from check_atlas import C, read_order
from eso import calibrate, exposure
from model import Order, whitening
from sulfur import depth

WIDTH = C/40000


def physical(c, m, centers, targets, sulfur):
    o = Order(c, m, centers)
    # Keep the atmosphere and continuum trained on IGRINS controls.
    # Replace the instrument kernel and sample the entire model grid.
    step = C*np.log(o.grid[1]/o.grid[0])
    v = step*np.arange(-int(60/step), int(60/step)+1)
    rotation = read_order(c, m)[5]
    kernel = np.asarray(convolve_rigid_rotation(np.exp(-4*np.log(2)*(v/WIDTH)**2), v, rotation))
    o.kernel = kernel/kernel.sum()
    o.nu = o.grid[::-1]
    o.x = (1e4*(1+o.rv/C)/o.nu-o.wave.mean())/np.ptp(o.wave)
    inside = slice(len(v)//2+6, -len(v)//2-6)
    base = o.observe(o.flux, o.p)[inside]
    grid = C*np.log(1e4/o.nu[inside])
    bank = {(t, "H2S"): None for t in targets}
    sulfide = o.response(25*depth(o, sulfur))[inside]
    for key in bank:
        bank[key] = sulfide
    for site in groups()[0].get(m, []):
        if site[0] in targets:
            for label, corrections in predict(site):
                bank[site[0], label] = o.level_response(corrections)[inside]
    if m == 86:
        bank[2.07405, "empirical"] = o.level_response({158572:-.20})[inside]
    if m == 76:
        q = states()["labels"]
        d = o.lines
        lines = d[np.all(q[d.u]-q[d.l] == [0,0,1,1,2,-1],axis=1) & (d.S >= 2e-24)]
        narrow = change(o, lines, "width", .5, o.absorption(lines))
        for t in targets:
            bank[t, "narrow"] = o.response(narrow)[inside]
    return (grid, base, base, o.rv), bank


def compare(a, b, bank_a, bank_b, fit, out):
    params, meta, obs, _, ref, u, w, tr, keep, control = fit
    out[0].append(params)
    mix = params["mix"]
    r = obs-ref
    whiten, _ = whitening(r, np.full_like(r, max(.012, params["rms"])), control, lag=35)
    # Standard-star flux and its gradient proxy residual depth and shift errors.
    transmission = np.nan_to_num(tr, nan=1.).clip(.1)
    sky = np.column_stack([.1*ref*np.log(transmission), .25*ref*np.gradient(np.log(transmission))])
    for (t, label), pred in bank_a.items():
        g = mix*np.interp(u, a[0], pred)+(1-mix)*np.interp(w, b[0], bank_b[t,label])
        v = mix*u+(1-mix)*w-C*np.log(t)
        use = keep & (abs(v) <= 50) & np.isfinite(r+np.gradient(ref))
        if not use.any():
            continue
        key = dict(**meta, target=t, proposal=label)
        out[2].append(pd.DataFrame(dict(**key, v=v[use], standard_flux=tr[use],
                                         residual=r[use], response=g[use])))
        local = np.column_stack([ref, ref*v/50., np.gradient(ref)])
        for cut in (.65,.85):
            core = use & (tr >= cut)
            if core.sum() < 18 or np.ptp(v[core]) < 35:
                continue
            apply = whiten(core)
            def pad(x):
                return np.pad(apply(x), ((0, 104-core.sum()),(0,0)))
            row = dict(**key, cut=cut, n=core.sum(), rms=np.std(r[core]),
                       reduction=np.sqrt(np.mean(r[core]**2))-np.sqrt(np.mean((r-g)[core]**2)),
                       peak=np.max(abs(g[core])))
            for name, mat in [("", local[:,:0]), ("free_", local)]:
                result = orthramp_gaussian(pad(r[:,None])[:,0],pad(mat),pad(g[:,None]),
                                            np.ones(104),gaussian_modes=pad(sky))
                row[name+"gain"] = float(2*result["score"][0]-result["q"][0])
                row[name+"norm"] = np.sqrt(float(result["q"][0]))
                row[name+"amplitude"] = float(result["amplitude"][0])
            out[1].append(row)


if __name__ == "__main__":
    name, *orders = sys.argv[1:]
    data = [exposure(p) for p in sorted(Path("data").glob("ADP*.fits"))]
    table = pd.read_csv("table4.csv")
    extra = pd.read_csv("anchors.csv")
    centers = np.unique(np.r_[extra.target, table.rest_um])
    sulfur = pd.concat([pd.DataFrame(dict(np.load(f"data/ayt{k}.npz"))) for k in ("K","")])
    out = [], [], []
    for m in map(int, orders):
        targets = np.unique(np.r_[table[table.order==m].rest_um, extra[extra.order==m].target])
        targets = targets[targets != 2.16681]
        if m == 82:
            targets = np.array([2.18466])
        (a, bank_a), (b, bank_b) = [physical(c,m,centers,targets,sulfur) for c in "AB"]
        for sci in data:
            if not sci["science"]:
                continue
            for chip,(x,_) in sci["chips"].items():
                sites = [t for t in targets if x[0]-5 < C*np.log(t) < x[-1]+5]
                if not sites:
                    continue
                subset = {key:g for key,g in bank_a.items() if key[0] in sites}
                for std in data:
                    if not std["science"] and std["night"] == sci["night"]:
                        fit = calibrate(sci,std,chip,m,a,b,centers,WIDTH)
                        if fit is not None:
                            compare(a,b,subset,bank_b,fit,out)
        print(m,len(out[1]),flush=True)
        for key, frame in zip(("fits","scores","samples"),[pd.DataFrame(out[0]),
                              pd.DataFrame(out[1]),pd.concat(out[2])]):
            frame.to_csv(f"{name}_{key}.csv",index=False,float_format="%.9g")
