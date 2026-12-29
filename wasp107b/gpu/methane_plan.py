"""Design a new methane test. Do not score it on the transit that motivated it."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular

from forecast import NOISE, ROOT, read
from noise import chunks
from observations import Observation, inputs, means, total
from observing import SIZE, margin, measured_design, required
from predictive import directions


def separate(a,b):
    # Limit the quadratic program to the spectra that reduce the achieved gap.
    left,right = [0],[0]
    best,gap = None,-np.inf
    for _ in range(80):
        try:
            w,upper = margin(a[:,left],b[:,right])
        except AssertionError:
            break
        i,j = np.argmin(w@a),np.argmax(w@b)
        value = w@(a[:,i]-b[:,j])
        if value>gap:
            best,gap = w,value
        if upper-value<1.e-6 or (i in left and j in right):
            break
        if i not in left:
            left.append(i)
        if j not in right:
            right.append(j)
    assert best is not None
    return best


def run():
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    noise = {k:total(g,k) for k in NOISE}
    c = noise["correlated"]
    time = np.load("work/noise2/scores.npz")["score"]
    cost = json.loads((ROOT/"superfineIso/check.json").read_text())["line_budget"]
    a,b = [read(job+"/response.npz") for job in ("methaneFine","methaneFiner")]
    for field in ("names","variants"):
        np.testing.assert_array_equal(a[field],b[field])
    high = Observation(np.zeros(len(c)),noise["base"],g["wave"])
    change = np.stack([np.linalg.norm(high.white(b[k]-a[k]),axis=0) for k in b["variants"]])
    print("Largest numerical change",change.max(),"line allowance",cost,flush=True)
    assert change.max()+cost<.3
    labels, spectra = [],[]
    for layers,data in ((132,a),(264,b)):
        for variant in b["variants"]:
            labels.extend(f"{name}/{layers}/{variant}" for name in b["names"])
            spectra.append(data[variant])
    spectra = np.column_stack(spectra)
    # The original coordinate contains information from both detectors.
    v,names,level = directions(g,c)
    i = list(names).index("means_noCH4")
    original = v[i]
    direct = {k:original@x-level[i] for k,x in zip(b["names"],b["base"].T)}
    bins = (g["bwave"]>=3.05)&(g["bwave"]<=3.45)
    cols = np.any(g["b"][bins]>0,axis=0)
    low = means(g,c,bins)
    native = Observation(np.zeros(len(c)),c,g["wave"],mask=cols)
    continuum = np.column_stack([np.ones(len(c)),g["wave"]-3.25])
    rng = np.random.default_rng(1076904)
    records,weights,metrics = {},{},{}
    for mode,obs in (("original",None),("means",low),("native",native),("extra",native)):
        if obs:
            x = obs.white(obs.observe(continuum))
            if mode=="extra":
                x = np.column_stack([x,obs.L.T@g["b"][bins][:,cols].T])
            y = obs.white(obs.observe(spectra-spectra[:,0:1]))
            y -= x@np.linalg.lstsq(x,y,rcond=1.e-10)[0]
        for family in ("ATMO","NEMESIS","abundance","combined"):
            tag = family+"_"+mode
            on,off = [],[]
            for j,name in enumerate(labels):
                state = name.split("/")[0]
                base = state.removesuffix("_without_CH4")
                member = (family=="combined" or base.endswith("_"+family)
                          or (family=="abundance" and base.endswith("_methane")))
                if member or "_" not in base:
                    (on if base==state else off).append(j)
            if obs:
                u = separate(y[:,on],y[:,off])
                w = solve_triangular(obs.L.T,u,lower=False)
                h = np.zeros(len(c))
                if obs is low:
                    h = obs.project.T@w
                else:
                    h[cols] = w
                np.testing.assert_allclose(h@continuum,0.,atol=1.e-8)
                if mode=="extra":
                    np.testing.assert_allclose(g["b"][bins]@(c@h),0.,atol=1.e-6)
            else:
                h = original
            np.testing.assert_allclose(h@c@h,1.,atol=1.e-6)
            sig = {k:np.sqrt(h@m@h) for k,m in noise.items()}
            t = h[None]@time
            extra = np.sum((h@g["shared"])**2)+h@((c-g["cov"])@h)
            sig["time"] = max(np.sqrt(np.sum(chunks(t,k)**2)+extra) for k in (1,10,20,40,80))
            proj = h@spectra
            left,right = on[np.argmin(proj[on])],off[np.argmax(proj[off])]
            unit = 2./np.abs(h).sum()
            lo,hi = proj[left]-cost*sig["base"],proj[right]+cost*sig["base"]
            sd = max(sig.values())
            d = (lo-hi)/sd
            weights[tag] = unit*h
            row = records[tag] = dict(n_on=len(on),n_off=len(off),weakest=labels[left],
                strongest=labels[right],d=d,noise=sig,gap_ppm=unit*(lo-hi),sd_ppm=unit*sd)
            if d>0.:
                test = row["test"] = measured_design(d,rng)
                z = required(SIZE,.5)*sd/np.sqrt(test["design"])
                row.update(reject_present_below=unit*(lo-z),reject_absent_above=unit*(hi+z))
            print(tag,round(d,4),row.get("test",{}).get("design"),flush=True)
            metrics[tag] = dict(value=d,unit="noise standard deviations")
    np.savez(out.with_name("weights.npz"),wave=g["wave"],detector=g["d"],col=g["col"],**weights)
    out.with_name("planning.json").write_text(json.dumps(dict(designs=records,projection=direct,
        grid=change.max(),line=cost,bins=int(bins.sum()),columns=int(cols.sum())),indent=2))
    out.write_text(json.dumps(dict(summary="Future CH4 contrast tests across fixed compositions, grids and calibration choices. No new observation.",metrics=metrics)))


if __name__=="__main__":
    run()
