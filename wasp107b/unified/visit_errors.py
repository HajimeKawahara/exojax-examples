"""Predict a single instrument after replacing one covariance term of Three."""
import json
import os
from pathlib import Path
import sys

import numpy as np

RULES = ("MIRIHalf","MIRIShort","MIRILarge","MIRITransfer","CameraTransfer")


def alternative(k,w,s,rule):
    from errors import law
    main = law(k,w,s,"Three")
    if rule=="MIRIFlat":
        return main+np.diag(80.**2-s*s) if k=="MIRI" else main
    if rule in ("MIRIFloor","MIRITail","MIRIBand"):
        if k!="MIRI":
            return main
        remove = {"MIRIFloor":True,"MIRITail":w<=10.5,"MIRIBand":(w>=8.)&(w<=10.)}
        return main-np.diag(s*s*remove[rule])
    assert rule in RULES
    change = "F444W" if rule=="CameraTransfer" else "MIRI"
    if k!=change:
        return main
    other = law(k,w,s,"Transfer")
    if rule.endswith("Transfer"):
        return other
    # Transfer adds the one-channel kernel at twice the reported error.
    kernel = (other-law(k,w,s,"Quoted"))/4.
    diag = np.diag(s*s)
    np.testing.assert_allclose(kernel.diagonal(),s*s)
    if rule=="MIRILarge":
        return main-diag+4.*kernel
    return main+(kernel-diag)*(.5 if rule=="MIRIHalf" else 1.)


def evaluate(src,n):
    from band_forecast import estimate, selected, summarize, visit
    from band_shape import BANDS, SHIFT, training
    from odds_table import read, supported, U
    from passbands import Sample, Observation
    r = read(src,"reference")
    with np.load(U/src/"draws.npz") as f:
        y,pi = f["y"],f["pi"][f["take"]]
        lw = training(src,n,r,f["lw"])
    name = src.replace("uInst","uInstPred").removesuffix("Ref")
    old = read(name,"integrals")[src]["values"]
    base,other = (selected(k+"-full") for k in ("Three","Transfer"))
    result = {}
    for k,(lo,hi) in BANDS.items():
        v,ix = base.obs[k],base.ix[k]
        j = r["labels"].index("full/drop"+k)
        labels,terms = [k+"/training"],[np.zeros(len(pi))]
        w = v.wave
        original = (lo<=w)&(w<=hi)
        left,right = SHIFT[k]
        union = original|((left<=w)&(w<=right))
        assert union.sum()==(22 if k=="F444W" else 4)
        for rule in ("Three",*RULES):
            if rule=="Three":
                p = v
            else:
                a = Sample(level="none",subset=[k],cut="full",
                           covariance=lambda key,x,s:alternative(key,x,s,rule))
                p = a.obs[k]
                np.testing.assert_array_equal(v.data,p.data)
                if (rule=="CameraTransfer")!=(k=="F444W"):
                    np.testing.assert_array_equal(v.cov,p.cov)
                    continue
                if rule.endswith("Transfer"):
                    np.testing.assert_array_equal(p.cov,other.obs[k].cov)
                if rule in ("MIRIHalf","MIRIShort"):
                    np.testing.assert_allclose(np.diag(p.cov),np.diag(v.cov))
                if rule=="MIRILarge":
                    slope = np.maximum(w-10.5,0.)*1000./1.5
                    np.testing.assert_allclose(p.cov,other.obs[k].cov+np.outer(slope,slope))
            for tag,mask in (("outside",~union),("rest",~original),("whole",v.mask)):
                obs = Observation(p.data,p.cov,p.wave,mask=mask)
                ll = visit(y,ix,obs,order=n)[0]
                terms.append(ll-.5*(obs.logdet+mask.sum()*np.log(2.*np.pi)))
                labels.append("/".join([k,rule,tag]))
        offset = lw[:,j]+r["log_z"][j]+np.log(pi)
        mass,cov = estimate(offset[:,None]+np.column_stack(terms),pi)
        t = summarize(mass)
        table = np.column_stack([t.log_z,t.ess,t.peak,np.sqrt(cov.diagonal())])
        rows = dict(zip(labels,table.tolist(),strict=True))
        for key,line in rows.items():
            if key.endswith("training"):
                ref = old["full/drop"+k]
            else:
                _,rule,tag = key.split("/")
                if tag=="outside" or rule not in ("Three","MIRITransfer","CameraTransfer"):
                    continue
                original_rule = "Three" if rule=="Three" else "Transfer"
                ref = old["/".join(["full",original_rule,k,tag])]
            np.testing.assert_allclose(line[0],ref[0],rtol=0.,atol=1.e-5)
            assert supported(line)==supported(ref)
            if n==192:
                np.testing.assert_allclose(line,ref,rtol=1.e-6,atol=1.e-6)
        result.update(rows)
    return result


def run(*sources):
    from odds_table import supported
    out = Path(os.environ["MCEG_RESULT"])
    records = {}
    for src in sources:
        low,high = [evaluate(src,n)for n in (96,192)]
        assert all(supported(low[k])==supported(r)for k,r in high.items())
        delta = max(abs(low[k][0]-r[0]) for k,r in high.items())
        assert delta<1.e-5
        print(src,len(high),sum(supported(r)for r in high.values()),delta,flush=True)
        records[src] = dict(change=delta,values=high)
        out.with_name("integrals.json").write_text(json.dumps(records,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Check a change to one visit covariance on the whole visit and outside both candidate intervals. Same four-visit atmosphere and fixed methane.")))


if __name__=="__main__":
    run(*sys.argv[1:])
