"""Check the absorbers behind the pressure-profile contrasts."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from budget import Source
from carbon import Sulfur
from challenge import spectra
from detector import matrix, sample
from family import hypothesis
from instrument import DISPERSION, DB
from molecular import band, NAMES
from passbands import U, arrays, layout
from planet import manifest, read_op
from repeat import view
from response_power import VARIANTS, read
from robust import design
from trial import digest


def suppress(job,*weights,controls=False):
    out = Path(os.environ["MCEG_RESULT"])
    group = read(job,"choices")
    keys = group["A"]+group["B"]
    split = len(group["A"])
    rows = [s.split("/") for s in keys]
    p = np.array([read(j,"scores")[k]["p"] for j,k in rows])
    quiet = spectra(keys)
    engine = Sulfur()
    source = Source("CO")
    stored = manifest("uIP","ip")
    _,profile = hypothesis(engine,"CS2+loss285",3400)
    masks = np.vstack([np.ones(8),1.-np.eye(8),np.ones(8)])
    masks[-1,[NAMES.index(k) for k in ("SO2","H2S","CS2")]] = 0.
    names = ("original",*NAMES,"all_S")
    if controls:
        keep = ("original","SO2","H2S","all_S")
        masks = masks[[names.index(s) for s in keep]]
        names = keep
    y = np.full((len(masks),*quiet.shape),np.nan)
    nu = np.asarray(engine.arts[0].nu_grid)
    high = np.full((len(nu),len(p)),np.nan)
    for t in np.unique(p[:,1]):
        ids = np.flatnonzero(p[:,1]==t)
        lines,mass = engine.traces(t,["CS2"])
        for b,name in enumerate(("mid","short","long")):
            fn = band(engine,b,p[ids[0]],lines,mass,profile)
            ops = read_op(stored,name)
            for i in ids:
                mix = source.profile(engine.pressure,p[i]) if "free-frontCS" in keys[i] else None
                curve = None
                if "fullCO-" in keys[i]:
                    from strata import pattern
                    tag = keys[i].split("-full")[1].split("@")[0]
                    curve = pattern(engine.pressure,tag)[:7]
                for j,m in enumerate(masks):
                    model = fn(m,p[i],mix,curve)
                    if b==j==0:
                        high[:,i] = model
                    for ix,start,w in ops:
                        y[j,np.asarray(ix),i] = sample(start,w,model)
            del fn,ops
        print(t,len(ids),flush=True)
        del lines,mass
    assert np.isfinite(y).all() and np.isfinite(high).all()
    np.testing.assert_allclose(y[0],quiet,atol=1.e-5,rtol=0.)
    gaps, scores = {},{}
    for name in weights:
        ref = read(name,"plans")
        assert ref["source"]==job
        with np.load(U/name/"weights.npz") as data:
            for label,h in data.items():
                ix,v,x = view(*label.split("/"))
                np.testing.assert_allclose(h@v.cov@h,1.,atol=1.e-6)
                np.testing.assert_allclose(h@x,0.,atol=1.e-6)
                values = np.array([h@v.observe(row[ix]) for row in y])
                g = values[:,:split].min(1)-values[:,split:].max(1)
                assert g[0]>=ref["tests"][label]["lower"]-1.e-5
                gaps[label] = dict(zip(names,g))
                scores[label] = values.tolist()
    if controls:
        earlier = read("uStockMask","gaps")
        assert earlier["job"]==job and earlier["split"]==split
        for label,r in gaps.items():
            for gas,d in r.items():
                assert abs(earlier["gaps"][label][gas]-d)<1.e-6
        np.savez(out.with_name("controls.npz"),**dict(zip(names,y)))
        out.with_name("scores.json").write_text(json.dumps(dict(split=split,names=names,scores=scores)))
        out.write_text(json.dumps(dict(summary="Repeated sulfur suppression, retaining both signed intervals and individual spectra.")))
        return
    files = [Path(DISPERSION),next(DB.glob("WAVE*.fits")),next(DB.glob("lte04400*.fits"))]
    assert read("uWeakShift","check")["inputs"]=={str(k):digest(k) for k in files}
    g = arrays()[0]
    samples = {k:matrix(nu,g,variant=k)@high for k in VARIANTS}
    assert all(np.isfinite(z).all() for z in samples.values())
    np.testing.assert_allclose(samples["base"],quiet[layout()[0]["G395H"]],atol=1.e-5,rtol=0.)
    np.savez(out.with_name("forecasts.npz"),**samples)
    out.with_name("gaps.json").write_text(json.dumps(dict(job=job,gaps=gaps,split=split)))
    out.write_text(json.dumps(dict(summary="Quiet-star gap of each original statistic after single and joint sulfur suppression. Restored reference spectra checked before applying nine G395H responses.")))


def vary(job,steps="32"):
    out = Path(os.environ["MCEG_RESULT"])
    meta = read(job,"gaps")
    split = meta["split"]
    models = dict(np.load(U/job/"forecasts.npz"))
    rng = np.random.default_rng(1576149)
    record,weights = {},{}
    with np.load(U/"uWeakShift/forecasts.npz") as f:
        for tag in ("native","means"):
            _,v,_ = view(tag,"Mix-full")
            sub = v.mask if tag=="native" else slice(None)
            changes = [(models[k][sub],f[k][sub]) for k in VARIANTS]
            r,h = design(tag,"Mix-full",None,split,int(steps),rng,changes)
            assert h is not None
            record[tag],weights[tag] = r,h
            print(tag,r["lower"],r["upper"],r["worst"]["n"],flush=True)
    assert record["native"]["upper"]>=record["means"]["lower"]-1.e-5
    np.savez(out.with_name("weights.npz"),**weights)
    out.with_name("plans.json").write_text(json.dumps(record))
    out.write_text(json.dumps(dict(summary="Profile separation under varying response and stellar maps. Conditional on the chosen planetary spectra.")))


def specificity(job,steps="32"):
    out = Path(os.environ["MCEG_RESULT"])
    n = read(job,"scores")["split"]
    data = dict(np.load(U/job/"controls.npz"))
    assert data["original"].shape[1]==2*n
    direct = np.c_[data["original"][:,n:],data["H2S"][:,n:]]
    rng = np.random.default_rng(334650)
    record,weights = {},{}
    for name,bank in (("no_SO2",data["SO2"]),("no_sulfur",data["all_S"]),("H2S",direct)):
        for tag in ("native","means","SOSS","F322W2","F444W","MIRI"):
            law = "Mix-full" if tag in ("native","means") else "Transfer-full"
            label = name+"/"+tag
            r,h = design(tag,law,bank,n,int(steps),rng)
            record[label] = r
            if h is not None:
                weights[label] = h
            print(label,r["lower"],r["upper"],flush=True)
    np.savez(out.with_name("weights.npz"),**weights)
    out.with_name("plans.json").write_text(json.dumps(record))
    out.write_text(json.dumps(dict(summary="Re-optimized contrasts after suppressing sulfur opacity and a direct test of the H2S reservoir in the balanced family.")))


if __name__=="__main__":
    mode = sys.argv[1]
    if mode=="retain":
        suppress(*sys.argv[2:],controls=True)
    else:
        {"suppress":suppress,"vary":vary,"specificity":specificity}[mode](*sys.argv[2:])
