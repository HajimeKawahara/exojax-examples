"""Check relative calibrations where two independent transits share wavelengths."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import chi2

from passbands import Sample, arrays, layout, U


def compare(obs,left,right,predictions,threshold=.90,weights=None,levels=None):
    g,_,pub,tables = arrays()
    groups,_ = layout()
    def edges(k):
        if k=="G395H":
            if np.array_equal(obs.ix[k],groups["Sing"]):
                e = pub["wave"]+np.array([[-.5],[.5]])*pub["width"]
            else:
                e = np.stack([g["lo"],g["hi"]])
        else:
            key = next(t for t in tables if np.array_equal(obs.ix[k],groups[t]))
            e = tables[key][0]
        return e[:,obs.obs[k].mask]
    a,b = edges(left),edges(right)
    r = np.maximum(0.,np.minimum(a[1,:,None],b[1])-np.maximum(a[0,:,None],b[0]))
    cover = r.sum(1)/(a[1]-a[0])
    use = cover>=threshold
    if not use.any():
        return {}
    r = r[use]/r[use].sum(1,keepdims=True)
    x,y = obs.obs[left],obs.obs[right]
    wave = x.wave[use]
    cov = x.cov[np.ix_(use,use)] + r@y.cov@r.T
    delta = x.data[use]-r@y.data
    chol = np.linalg.cholesky(cov)
    white = lambda v:solve_triangular(chol,v,lower=True)
    one = white(np.ones(len(delta)))
    report = dict(n=len(delta),lo=min(wave),hi=max(wave),min_coverage=min(cover[use]),
                  sd=float(1./np.linalg.norm(one)))
    for key,model in predictions.items():
        correction = x.observe(model[obs.ix[left]])[use]-r@y.observe(model[obs.ix[right]])
        d = white(delta-correction)
        level = (d@one)/(one@one)
        err = d-one*level
        record = dict(level=level,max_correction=max(abs(correction)))
        if len(d)>1:
            q = err@err
            record.update(q=q,df=len(d)-1,upper=chi2.sf(q,len(d)-1))
        if len(d)>2:
            j = np.stack([one,white(wave-wave.mean())],axis=1)
            beta = np.linalg.lstsq(j,d,rcond=None)[0]
            q2 = np.sum((d-j@beta)**2)
            if weights is not None:
                h = solve_triangular(chol.T,np.linalg.pinv(j)[1])
                np.testing.assert_allclose(h@(delta-correction),beta[1],atol=1.e-7)
                weights[left] = (obs.ix[left][x.mask][use],h)
                weights[right] = (obs.ix[right][y.mask],-h@r)
                if levels is not None:
                    u = solve_triangular(chol.T,one)/(one@one)
                    levels[left],levels[right] = u,-u@r
                    np.testing.assert_allclose(u@(delta-correction),level,atol=1.e-7)
                    np.testing.assert_allclose(u@cov@h,0.,atol=1.e-7)
            record.update(slope_ppm_um=beta[1],slope_sd=np.sqrt(np.linalg.inv(j.T@j)[1,1]),
                          slope_q=q2,slope_upper=chi2.sf(q2,len(d)-2))
        report[key] = record
    return report


def run(*solutions):
    out = Path(os.environ["MCEG_RESULT"])
    obs = Sample(mode="all",cut="full")
    models = {"raw":np.zeros_like(layout()[1])}
    for item in solutions:
        job,family = item.split("/")
        with np.load(U/job/"fits.npz") as f:
            models[item] = f[str(f[family+"_best"])+"_y"]
    report = {}
    for a,b in [("F322W2","G395H"),("F444W","G395H"),("SOSS","F322W2"),
                ("F444W","F322W2"),("MIRI","G395H")]:
        pair = a+"-"+b
        report[pair] = compare(obs,a,b,models)
        print(pair,report[pair]["n"],report[pair]["raw"],flush=True)
    for mode in ("all","sing"):
        for variant in ("","tshirt","Pegasus"):
            for threshold in (.9,.99):
                # Compare only to the same arm, excluding the F322W2 step.
                choice = Sample(mode=mode,camera=variant,omit={
                     "F322W2":[(0.,2.90),(3.70,6.)],"F444W":[(4.97,6.)]})
                for k in ("F322W2","F444W"):
                    pair = f"{k}-{mode}-{variant or 'primary'}-{threshold}"
                    report[pair] = compare(choice,k,"G395H",models,threshold)
    out.with_name("calibration.json").write_text(json.dumps(report,indent=2))
    out.write_text(json.dumps(dict(summary="Independent visit differences at 90 percent overlap. Raw and model-corrected shape comparisons are diagnostic.",
        metrics={k:dict(value=v["raw"]["level"],unit="ppm") for k,v in list(report.items())[:5]})))


if __name__=="__main__":
    run(*sys.argv[1:])
