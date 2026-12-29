"""Can modest wavelength errors or wavelength-correlated noise erase the MIRI mismatch?"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.stats import t

from forecast import ROOT,read
from miri import spectra
from transport import continuum,remove,K
from visits import select


def run():
    out = Path(os.environ["MCEG_RESULT"])
    label,e,y,s = next(spectra())
    w = e.mean(0)
    x = continuum(w,2)
    f = read("regMIRI/predictions.npz")
    score = json.loads((ROOT/"visitArchive/scores.json").read_text())["MIRI"]["primary"]
    h = read("reportedAxes/weights.npz")["MIRI_weights"]
    shifts = []
    for dv in np.arange(-75,76)*.002:
        a,b = select(f,score["pair"],e+dv)
        r = remove(x/s[:,None],(y[:,None]-a)/s[:,None])
        shifts.append(dict(shift=float(dv),nearest=max(h@a),q=min((r*r).sum(0))))
    a,b = select(f,score["pair"],e)
    delta = h@y-max(h@a)
    rows = []
    def assess(cov,form,amp,length):
        L = np.linalg.cholesky(cov)
        def white(v):
            return solve_triangular(L,v,lower=True)
        design = np.column_stack([white(x),white(a-a[:,:1]),white(b-a[:,:1]),L.T@h])
        sd = np.linalg.norm(L.T@h)
        d = np.linalg.svd(design,compute_uv=False)
        df = len(w)-np.sum(d>d[0]*1.e-10)
        r = remove(design,white(y-a[:,0]))
        est = np.linalg.norm(r)/np.sqrt(df)
        z = delta/(est*sd)
        rows.append(dict(form=form,amp=float(amp),length=float(length),df=int(df),sd=sd,scale=est,
                    z=delta/sd,student=z,tail=t.sf(z,df),bound=sd*K))
    distance = abs(w[:,None]-w)
    # Smooth and oscillatory additive errors. Keep the same test direction.
    for amp in (0,50,100,150,200):
        for length in np.geomspace(.05,2.,31):
            d = distance/length
            for name,k in (("exponential",np.exp(-d)),("smooth",np.exp(-.5*d*d)),
                           ("ripple",np.cos(2.*np.pi*d))):
                assess(np.diag(s*s)+amp**2*k,name,amp,length)
    table = {"shifts":shifts,"covariance":rows,"gap":delta,"sd_needed":delta/K,
             "aligned_marginal_sd":delta/K/(abs(h)@s)}
    for form in ("exponential","smooth","ripple"):
        for amp in (0,50,100,150,200):
            sub = [r for r in rows if r["form"]==form and r["amp"]==amp]
            print(form,amp,"worst z, t, tail",min(r["z"] for r in sub),
                 min(r["student"] for r in sub),max(r["tail"] for r in sub))
    print("Best shift",min(shifts,key=lambda x:x["q"]))
    out.with_name("stress.json").write_text(json.dumps(table,indent=2))
    out.write_text(json.dumps(dict(summary="Wavelength shifts and unregistered smooth, local and oscillatory covariance sensitivity on the spent primary visit.",
       metrics=dict(gap=dict(value=delta,unit="ppm"),needed=dict(value=delta/K,unit="ppm")))))


if __name__=="__main__":
    run()
