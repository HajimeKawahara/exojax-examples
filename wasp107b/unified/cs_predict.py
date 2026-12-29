"""Are the two-band forecasts of low CS2 at low pressures reproducible?"""
import json
import os
from pathlib import Path
import sys

import numpy as np

from co_predict import likelihoods
from odds_table import read, supported, U
from two_bands import compare, estimate, summarize, MODES


def scores(y,pi,lw,n):
    return {mode:compare("",n,mode,(y,pi,lw)) for mode in ("base","peak")}


def run(job):
    out = Path(os.environ["MCEG_RESULT"])
    r = read(job,"control")
    src = r["source"]
    info = read(src,"reference")
    assert info["model"]=="weak" and r["profile"] in ("CS2-deep-4-30","CS2-deep-4-300")
    cols = [info["labels"].index(v+"/joint") for v in MODES]
    with np.load(U/src/"draws.npz") as a:
        pi = a["pi"][a["take"]]
        offset = a["lw"][:,0]+info["log_z"][0]-a["ll"][:,0]+np.log(pi)
        y = a["y"]
        mass,cov = estimate(a["ll"][:,cols]+offset[:,None],pi)
    t = summarize(mass)
    original = np.column_stack([t.log_z,t.ess,t.peak,np.sqrt(cov.diagonal())])
    gold = np.column_stack([info[k] for k in ("log_z","ess","peak","error")])[cols]
    np.testing.assert_allclose(original,gold,rtol=1.e-7,atol=1.e-6)
    lw = np.load(U/"uLevelWeightsCS/weights.npz")[src][:,cols]
    old = scores(y,pi,lw,192)
    for mode,ref in (("base","uTwoBandsCSAligned"),("peak","uPeakCSAligned")):
        previous = read(ref,"two")[src]
        for k,s in old[mode].items():
            for name in ("estimates","terms"):
                np.testing.assert_allclose(s[name],previous[k][name],atol=1.e-6,rtol=0.)
            assert s["supported"]==previous[k]["supported"]
    data = dict(source=src,views=MODES,uniform=original.tolist(),control=old,results={})
    with np.load(U/job/"decline.npz") as f:
        planets,log_cs,expected = f["y"],f["log_cs"],f["ll"]
    for i,shift in enumerate(r["shifts"]):
        y = planets[i]
        for n in (96,192):
            ll = likelihoods(y,n)[:,:4]
            if n==96:
                np.testing.assert_allclose(ll,expected[i],atol=1.e-6,rtol=0.)
            mass,cov = estimate(ll+offset[:,None],pi)
            t = summarize(mass)
            table = np.column_stack([t.log_z,t.ess,t.peak,np.sqrt(cov.diagonal())])
            valid = [bool(supported(x)) for x in table]
            levels = scores(y,pi,t.log_weights,n)
            if n==96:
                first,flags,low = table,valid,levels
                continue
            delta = np.max(abs(first[:,0]-table[:,0]))
            assert valid==flags
            for mode,values in levels.items():
                for k,v in values.items():
                    before = low[mode][k]
                    assert v["supported"]==before["supported"]
                    assert supported(v["terms"][0])==supported(before["terms"][0])
                    for key in ("terms","estimates"):
                        d = np.asarray(v[key])-before[key]
                        delta = max(delta,abs(d[:,0] if key=="terms" else d).max())
            assert delta<1.e-5,delta
        x = log_cs[i]
        w = np.exp(t.log_weights).T
        record = dict(joint=table.tolist(),valid=valid,levels=levels,delta=delta,
            edges=(w@np.column_stack([x<-11.8,x>-3.2])).tolist(),
            log_cs=[np.quantile(x,[.16,.5,.84],method="inverted_cdf",weights=a).tolist() for a in w])
        data["results"][str(shift)] = record
        out.with_name("tests.json").write_text(json.dumps(data,allow_nan=False))
        print(job,shift,valid,delta,flush=True)
    out.write_text(json.dumps(dict(summary="Joint integrals and masked level forecasts at two prior shifts. Compare with uniform controls, check all support before interpretation.")))


def compare_shifts(*jobs):
    """Compare each prior translation separately with the uniform model."""
    import csv
    from odds_table import compare as odds
    out = Path(os.environ["MCEG_RESULT"])
    assert len(jobs)==2
    rows = [read(j,"tests") for j in jobs]
    assert len({d["source"] for d in rows})==2
    assert rows[0]["results"].keys()==rows[1]["results"].keys()
    control = read("uLevelWeightsCS","checks")
    tests = [(v,"") for v in MODES]+[("native","means")]
    tests += [(k+"/"+v,"") for k in ("base","peak") for v in MODES]
    tests += [(v,k+"/"+v) for k in ("base","peak") for v in MODES]

    def values(d,shift):
        if shift is None:
            old = control[d["source"]]
            joint = [old["table"][old["labels"].index(v+"/joint")] for v in MODES]
            np.testing.assert_allclose(np.array(joint)[:,0],np.array(d["uniform"])[:,0],
                                       atol=1.e-5,rtol=0.)
            forecasts = d["control"]
        else:
            q = d["results"][shift]
            joint,forecasts = q["joint"],q["levels"]
        data = dict(zip(MODES,joint,strict=True))
        for k in ("base","peak"):
            for v,row in zip(MODES,joint,strict=True):
                left,right = [forecasts[k][v+"/Three/"+a]["terms"] for a in ("F444W","MIRI")]
                np.testing.assert_allclose(left[0],right[3],rtol=0.,atol=1.e-10)
                # The saved masked integral is relative to the full integral.
                z,*diagnostics = left[0]
                data[k+"/"+v] = [z+row[0],*diagnostics]
        return data

    table = []
    for shift in rows[0]["results"]:
        a,b = [{d["source"]:values(d,x) for d in rows} for x in (shift,None)]
        for r in odds(a,b,tests):
            r["declining"] = r.pop("full")
            r["uniform"] = r.pop("omission")
            table.append(dict(shift=shift,**r))
    with out.with_name("comparisons.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=table[0])
        writer.writeheader()
        writer.writerows(table)
    out.write_text(json.dumps(dict(summary="Declining versus uniform CS2 on the same prior. Compare both transformations, both seeds and the support of the level tests separately.")))


if __name__=="__main__":
    if sys.argv[1]=="table":
        compare_shifts(*sys.argv[2:])
    else:
        run(sys.argv[1])
