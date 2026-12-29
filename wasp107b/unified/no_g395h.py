"""Use fitted planets from three or four visits to predict G395H."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp, ndtr

from band_forecast import visit
from detail import conditional
from marginal import spots
from native import filters, stellar
from passbands import U, VISITS, layout, spec


from solve import activity, contamination
from methods.uniform_amplitude.amplitude import log_average


def run(order,*jobs):
    order = int(order)
    out = Path(os.environ["MCEG_RESULT"])
    spectra,rows = [],{}
    for job in jobs:
        root = U/job
        with np.load(root/"fits.npz") as saved:
            for key,s in json.loads((root/"scores.json").read_text()).items():
                if set(s["chi"]) not in (set(VISITS[1:]),set(VISITS)-{"G395H","SOSS"}):
                    continue
                assert 15 not in s["free"]
                assert s["status"]>0 and s["optimality"]<20.
                # A displaced start may leave a fixed, unused value on G395H.
                # Remove it before integrating over the held-out stellar prior.
                p = np.array(s["p"])
                p[16:20] = 0.
                spectra.append(saved[key+"_y"]/contamination(p,3400))
                rows[job+"/"+key] = dict(q=s["cost"],p=s["p"],
                    best=key==str(saved[key.rsplit("_",1)[0]+"_best"]))
    y = np.stack(spectra)
    groups = layout()[0]
    obs,op = conditional()
    names,W,_ = filters(obs,op)
    assert len(names)==12
    lp,pred = stellar(y,obs,op,W,order)
    f,_ = spots(order)
    norm = logsumexp(lp,axis=1)
    w = np.exp(lp-norm[:,None,:])
    value = W@obs.data
    check = 0.
    for mode,j in (("native",0),("means",1),("sing",None),("all",None)):
        v = spec(mode)
        ix = groups["Sing" if mode=="sing" else "G395H"]
        halves,_ = visit(y,ix,v,order=order,split=True)
        a = logsumexp(halves,axis=1)
        # The negative branch is exactly linear in the chord fraction.
        base = y[:,ix].T
        r = v.white(v.data[:,None]-v.observe(base))
        h = v.white(v.observe(-base*activity(3400)[1][ix,None]))
        chord = log_average((h*r).sum(0),(h*h).sum(0),-.05,0.)
        exact = np.logaddexp(chord-.5*(r*r).sum(0)-np.log(2.),halves[:,1])
        print(mode,"chord correction",abs(a-exact).max(),flush=True)
        if j is not None:
            check = max(check,float(abs(a-norm[:,j]).max()))
            np.testing.assert_allclose(a,norm[:,j],atol=1.e-6,rtol=0.)
        for r,d,delta in zip(rows.values(),exact,exact-a):
            r[mode] = d-.5*(v.logdet+len(v.data)*np.log(2.*np.pi))
            r[mode+"_correction"] = delta
    for i,r in enumerate(rows.values()):
        r["extra"] = norm[i,0]-norm[i,1]-.5*op.rank*np.log(2.*np.pi)
        r["extra"] += r["native_correction"]-r["means_correction"]
        r["star"] = (w[i].T@f).tolist()
        delta = value-pred[i]
        a = w[i,:,1]
        z = a@delta
        cdf = a@ndtr(delta)
        bound = np.minimum(1.,2.*len(names)*np.minimum(cdf,1.-cdf))
        sd = np.sqrt(1.+a@(delta-z)**2)
        r["lines"] = {s:dict(residual=z[j],sd=sd[j],bound=bound[j]) for j,s in enumerate(names)}
    print(len(rows),"forecasts. Maximum log likelihood error",check,flush=True)
    out.with_name("g395h.json").write_text(json.dumps(dict(rows=rows,order=order,error=check)))
    out.write_text(json.dumps(dict(summary="Point forecasts of G395H with a single integrated stellar fraction. No new exposure.")))


if __name__=="__main__":
    run(*sys.argv[1:])
