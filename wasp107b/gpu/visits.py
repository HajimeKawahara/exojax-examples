"""Frozen independent visit forecasts, geometry, size and simulation checks."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from forecast import read, ROOT
from transport import critical, calibrate, measure, LEVEL, TAIL

# Bounds refer to eligible centers. Additional edges permit fractional coverage.
BANDS = {"F322W2":(2.45,3.95,1,90.),"F444W":(3.89,4.97,1,90.),
         "SOSS":(1.13,2.80,2,140.),"MIRI":(5.55,8.90,2,100.)}


def one_grid(band,native):
    suffix = "Expansion" if native else "Models"
    if band in ("SOSS","MIRI"):
        source = ("short" if band=="SOSS" else "long")+suffix
        if band=="MIRI" and native:
            source = "longExtension"
        d = read(source+"/predictions.npz")
        modes = [k for k in ("base","wide","narrow","cool","coarse") if k in d]
        return d["edges"],d["names"],modes,np.stack([d[k] for k in modes],axis=-1)
    d = read("directNative/camera.npz" if native else "instruments/nircam.npz")
    k = d["band"]==int(band=="F444W")
    modes = ["reference","wide","narrow","cool","blue","red"]
    x = np.stack([d[key][k] for key in modes],axis=-1)
    edges,names = d["edges"][:,k],d["names"]
    if native:
        fig = read("cameraExpansion/predictions.npz")
        np.testing.assert_array_equal(d["edges"],fig["edges"])
        t = np.stack([fig[key][k] for key in ["base",*modes[1:]]],axis=-1)
        x = np.concatenate([x,t],axis=1)
        names = np.r_[names,fig["names"]]
    if band=="F322W2":
        other = read("short"+suffix+"/predictions.npz")
        keys = [key for key in names if key in other["names"]]
        ix = [list(other["names"]).index(key) for key in keys]
        keep = other["cam_edges"][1]<=edges[0,0]+1.e-6
        low = np.stack([other["cam_"+mode][keep][:,ix] for mode in
                        ("base","wide","narrow","cool","base","base")],axis=-1)
        x = np.vstack([low,x[:,[list(names).index(name) for name in keys]]])
        edges = np.column_stack([other["cam_edges"][:,keep],edges])
        names = np.array(keys)
    assert edges.shape[1]==(100 if band=="F322W2" else 72)
    return edges,names,modes,x


def forecast(band):
    edges,names,modes,x = one_grid(band,False)
    e,full,m,y = one_grid(band,True)
    np.testing.assert_array_equal(edges,e)
    assert m==modes
    assert np.isfinite(x).all() and np.isfinite(y).all()
    names = np.r_[names,[k if k.startswith("Fig2_") else "full_"+k for k in full]]
    assert len(set(names))==len(names)
    return edges,names,modes,np.concatenate([x,y],axis=1)


def rebin(table,edges):
    a = table["edges"]
    b = np.minimum(edges[1,:,None],a[1])-np.maximum(edges[0,:,None],a[0])
    b = np.maximum(0.,b)
    assert np.all(b.sum(1)>0.)
    f = table["spectra"]
    return ((b/b.sum(1)[:,None])@f.reshape(len(f),-1)).reshape(len(b),*f.shape[1:])


def select(table,pair,edges):
    models = rebin(table,edges)
    def family(key):
        return np.column_stack([models[:,list(table["names"]).index(k)] for k in key.split("+")])
    return tuple(map(family,pair))


def geometry(band,edges):
    lo,hi,_,_ = BANDS[band]
    if band.startswith("F"):
        return edges
    bins = np.linspace(lo,hi,23 if band=="MIRI" else 601)
    return np.array([bins[:-1],bins[1:]])


def variants(band,table):
    if band=="MIRI":
        return
    stars = read("spotSpectra/photons.npz")
    np.testing.assert_allclose(stars[band+"_edges"],table["edges"])
    table["spots"] = stars[band]
    if band=="SOSS":
        d = read("fineShort/predictions.npz")
        np.testing.assert_array_equal(d["edges"],table["edges"])
        table.update(finer=d["base"],fine_names=np.array(
            ["full_"+k if k.startswith("sulfur") else k for k in d["names"]]))


def freeze(band,preferred,alternative):
    out = Path(os.environ["MCEG_RESULT"])
    edges,names,modes,x = forecast(band)
    pair = preferred,alternative
    lo,hi,degree,noise = BANDS[band]
    grid = geometry(band,edges)
    table = dict(edges=edges,names=names,modes=modes,spectra=x,reference=grid)
    left,right = select(table,pair,grid)
    w = grid.mean(0)
    sigma = np.full_like(w,noise)
    axes,_,_,r = critical(w,sigma,left,right,degree)
    variants(band,table)
    if "spots" in table:
        from activity import stress
        r["sensitivity"] = stress(table,grid,pair,axes[:,0],r)
    seed = 1074100+list(BANDS).index(band)
    checks = calibrate(r,seed)
    table.update(axes=axes)
    np.savez(out.with_name("predictions.npz"),**table)
    report = dict(band=band,pair=pair,lo=lo,hi=hi,degree=degree,assumed_ppm=noise,seed=seed,
                  size=LEVEL,tail=TAIL,checks=checks,design=r)
    out.with_name("rules.json").write_text(json.dumps(report,indent=2))
    print(band,pair,"power",r["minimum"],"tails",checks["forecast"]["size"],flush=True)
    out.write_text(json.dumps(dict(summary=band+" quantitative forecast frozen. Require a separate verified gate before any visit access.",
        metrics=dict(min_power=dict(value=r["minimum"][0],unit="probability before control"),
                     baseline_min_power=dict(value=r["minimum"][1],unit="probability before control"),
                     false_rejection_rate=dict(value=TAIL,unit="probability upper bound")))))


def gate(job):
    from provenance import verified
    from visit_io import synthetic
    from visit_test import evaluate
    out = Path(os.environ["MCEG_RESULT"])
    audit = verified(ROOT/job,"preregister")
    x = read(job+"/predictions.npz")
    spec = json.loads((ROOT/job/"rules.json").read_text())
    edges = x["reference"]
    w = edges.mean(0)
    sig = np.full_like(w,spec["assumed_ppm"])
    left,right = select(x,spec["pair"],edges)
    axes,_,_,r = critical(w,sig,left,right,spec["degree"])
    np.testing.assert_allclose(axes,x["axes"])
    np.testing.assert_allclose(r["limit"],spec["design"]["limit"])
    z = np.random.default_rng(spec["seed"]+40).standard_normal(len(w))*sig
    test = left[:,0]+z
    blob = synthetic(spec["band"],edges,test,sig)
    via_parser,_ = evaluate(blob,spec,x)
    ordinary = measure(w,sig,test,left,right,spec["degree"])
    shifted = measure(w,sig,test+10.*sig**2*axes[:,0],left,right,spec["degree"])
    spoiled = measure(w,sig,test+10.*sig**2*axes[:,0]+10.*z,left,right,spec["degree"])
    assert ordinary["result"]=="inconclusive" and shifted["result"]=="reject"
    assert spoiled["result"]=="invalid"
    assert via_parser["result"]=="inconclusive"
    np.testing.assert_allclose(via_parser["stats"],ordinary["stats"],atol=.01)
    audit.update(band=spec["band"],control=ordinary["result"],positive=shifted["result"],
                 negative=spoiled["result"])
    out.with_name("gate.json").write_text(json.dumps(audit,indent=2))
    out.write_text(json.dumps(dict(summary=spec["band"]+" verified with synthetic data only.")))


if __name__=="__main__":
    if sys.argv[1]=="gate":
        gate(sys.argv[2])
    else:
        freeze(*sys.argv[1:])
