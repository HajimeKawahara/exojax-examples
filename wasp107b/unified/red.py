"""Remove only the red-end MIRI calibration prior and repeat the conditional forecast."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from band_forecast import estimate, selected, summarize, visit, U
from errors import law
from observations import Observation
from passbands import Sample


def run(src):
    out = Path(os.environ["MCEG_RESULT"])
    a = np.load(U/src/"draws.npz")
    orig = json.loads((U/(src[:-3]+"Forecast")/"predictions.json").read_text())
    pi = a["pi"][a["take"]]
    y = a["y"]
    ref = selected("Edge-full")
    def calc(s,k):
        return visit(y,s.ix[k],s.obs[k])[0]
    key = "MIRI"
    shift = calc(selected("Three-full"),"F322W2")-calc(ref,"F322W2")
    base = a["lw"][:,9]-calc(ref,key)
    rows = {}
    for name in ("","Eureka","CASCADe","TEATRO"):
        m = Sample(cut="full",level="none",miri=name,subset=[key],
                   covariance=lambda k,w,s:law(k,w,s,"Edge"))
        ix = m.ix[key]
        original = m.obs[key]
        x = np.maximum(original.wave-10.5,0.)*1000./1.5
        if not name:
            np.testing.assert_allclose(original.cov,ref.obs[key].cov,atol=1.e-8)
        for slope in (0,1000):
            c = original.cov if slope else original.cov-np.outer(x,x)
            v = Observation(original.data,c,original.wave)
            full = visit(y,ix,v)[0]-v.logdet/2
            for cut in (10.5,11,12):
                mask = v.wave>cut
                if not mask.any():
                    continue
                train,tails = visit(y,ix,v,mask)
                train -= np.log(v.L.diagonal()[~mask]).sum()
                for rule,change in (("Edge",0.),("Three",shift)):
                    j = f"{name or 'primary'}/{rule}/{cut}"
                    data = np.column_stack((train,full))+(base+change)[:,None]
                    q = summarize(data)
                    _,cov = estimate(data+np.log(pi[:,None]),pi)
                    n = int(mask.sum())
                    val = q.log_z[1]-q.log_z[0]-.5*n*np.log(2.*np.pi)
                    u = np.exp(q.log_weights[:,0])
                    score = u@tails
                    row = dict(n=n,logp=val,cdf=score,ess=q.ess.tolist(),peak=q.peak.tolist(),
                        sd=np.sqrt(cov.diagonal()).tolist(),training=q.log_z[0])
                    if not name and slope and cut>=11 and rule=="Edge":
                        check = orig["Edge-red"+str(cut)]
                        np.testing.assert_allclose([val,score],[check["logp"],check["depth_percentile"]],atol=1.e-7,rtol=0.)
                        for k,t in (("ess","ess"),("peak","peak"),("sd","selection_sd")):
                            np.testing.assert_allclose(row[k],check[t][::-1],atol=1.e-7,rtol=1.e-9)
                    if cut==10.5 and slope:
                        np.testing.assert_allclose(row["training"],rows[j][0]["training"],atol=1.e-7)
                    rows.setdefault(j,{})[slope] = row
        print(name or "primary",len(v.wave),flush=True)
    out.with_name("forecasts.json").write_text(json.dumps(rows))
    out.write_text(json.dumps(dict(summary="Predict red MIRI from shorter wavelengths. Remove only the broad prior on a linear correction beyond 10.5 microns. Same transit in four extractions.")))


if __name__=="__main__":
    run(sys.argv[1])
