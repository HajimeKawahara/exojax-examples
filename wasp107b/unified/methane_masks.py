"""Trace fixed G395H separation through the existing ExoJAX gas switches."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from detail import Conditional, conditional
from molecular import band, layout, manifest, NAMES, read_op, sample, Sulfur, U
from strata import pattern


def labels():
    eyes = np.eye(8)
    c,h = (eyes[NAMES.index(s)] for s in ("CO","CH4"))
    masks = dict(zip(NAMES,1.-eyes))
    return dict(full=np.ones(8),**masks,omit_both=1.-c-h,only_CO=c,only_CH4=h,continuum=0.*c)


def spectra(out,grid,reference,profiles=None,displace=None):
    ip = {"Interior":"uIP","PairFine":"uIPFine","PairHigh":"uIPHigh"}[grid]
    engine = Sulfur(jobs=tuple("u"+s+grid for s in ("Mid","Short","Long")),
                    grid="uCarbon"+grid,ip=ip)
    groups = json.loads((U/"uMethaneSeparation/windows.json").read_text())["names"]
    keys = list(dict.fromkeys(k for g in groups if "CS2-deep" in g for k in g.split(",")))
    if profiles is not None:
        keys = list(profiles)
    ops = read_op(manifest(ip,"ip"),"mid")
    index,waves = layout()
    rows = index["G395H"]
    with np.load(U/ip/"stellar.npz") as f:
        ratio = f["ratios"][rows,list(f["temp"]).index(3400)]-1.
    data = {}
    for t in (510,520):
        lines,mass = engine.traces(t,["CS2"])
        fn = None
        for k in keys:
            if not k.endswith(str(t)):
                continue
            j,name = k.split("/")
            p = np.array(json.loads((U/j/"scores.json").read_text())[name]["p"])
            tag = profiles[k] if profiles is not None else name.split("-full")[1].split("@")[0]
            curve = pattern(engine.pressure,tag)
            if fn is None:
                fn = band(engine,0,p,lines,mass)
            states = displace(p) if displace else [(p,m) for m in labels().values()]
            pred = np.full((len(states),len(waves)),np.nan)
            for i,(point,mask) in enumerate(states):
                y = fn(mask,point,curve=curve)
                for ix,start,w in ops:
                    pred[i,np.asarray(ix)] = sample(start,w,y)
            f = p[15]
            color = (1.-min(f,0.)*ratio)/(1.+max(f,0.)*ratio)
            data[k] = x = pred[:,rows]*color
            assert np.isfinite(x).all()
            if not displace and "@0_" in name:
                np.testing.assert_allclose(x[0],x[1+NAMES.index("CH4")],atol=1.e-6,rtol=0.)
            if grid=="Interior":
                with np.load(U/j/"fits.npz") as old:
                    np.testing.assert_allclose(x[0],old[name+"_y"][rows],atol=1.e-5,rtol=0.)
            with np.load(U/reference/"forecasts.npz") as old:
                if k in old:
                    np.testing.assert_allclose(x[0],old[k][rows],atol=1.e-5,rtol=0.)
            print(k,flush=True)
        del fn,lines,mass
    assert len(data)==(len(profiles) if profiles is not None else 8)
    np.savez(out.with_name("spectra.npz"),**data)
    return "Restored the fixed G395H predictions before opacity suppression at fixed bulk composition."


def compare(out,job):
    obs,op = conditional()
    ref = json.loads((U/"uMethaneSeparation/windows.json").read_text())
    arrays = dict(np.load(U/job/"spectra.npz"))
    keys = [g for g in ref["names"] if "CS2-deep" in g]
    z = np.stack([np.subtract(*(arrays[k] for k in g.split(",")))[:,obs.mask] for g in keys])
    def moments(t):
        w = z@t.T
        return np.stack([(w*w).sum(-1),(w*w[:,:1]).sum(-1)])
    whole = moments(op.T)
    if job.endswith("Grid"):
        np.testing.assert_allclose(whole[0,:,0],[ref["extra"][ref["names"].index(k)] for k in keys],
                                   atol=1.e-7,rtol=0.)
    stats = dict(detail=whole)
    for lo,hi in ((4.50,5.),(3.05,3.55)):
        mask = (obs.wave>=lo)&(obs.wave<=hi)
        for order,ix in (("first",mask),("last",~mask)):
            v = moments(Conditional(obs.cov,op.bins,ix).T)
            stats[f"{lo}-{hi}_{order}"] = v if order=="first" else whole-v
    rows = {}
    for tag,(norm,dot) in stats.items():
        assert norm.min()>-1.e-9 and np.all(dot**2<=norm*norm[:,:1]+1.e-8)
        rows[tag] = dict(squared=norm.tolist(),projection=(dot/norm[:,:1]).tolist())
    out.with_name("tests.json").write_text(json.dumps(dict(pairs=keys,masks=list(labels()),tests=rows)))
    return "Squared separation and signed component along the full difference in each interval, in both orders."


if __name__=="__main__":
    dest = Path(os.environ["MCEG_RESULT"])
    message = (spectra if sys.argv[1]=="spectra" else compare)(dest,*sys.argv[2:])
    dest.write_text(json.dumps(dict(summary=message)))
