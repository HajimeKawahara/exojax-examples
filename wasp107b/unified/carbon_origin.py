"""Identify the measured contrasts that change the four-visit CO forecasts."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from detail import conditional, Conditional
from native import filters, stellar, update
from odds_table import read, U
from orthogonal import clean
from solve import contamination


def run():
    target = Path(os.environ["MCEG_RESULT"])
    x = read("uCarbonPredG384","g395h")["rows"]
    with np.load(U/"uCarbonHold/fits.npz") as a:
        y = np.stack([a[k.split("/")[1]+"_y"]/contamination(np.array(v["p"]),3400)
                      for k,v in x.items()])
    obs,op = conditional()
    names,w,_ = filters(obs,op)
    gases,h,*_ = clean(obs,op)
    keep = ["CO","COOnly","CS2Only"]
    signals = np.vstack((w[names.index("CO")],h[[gases.index(k) for k in keep]]))
    value = signals@obs.data
    np.testing.assert_allclose(signals@obs.cov@op.bins.T,0.,atol=1.e-8)
    np.testing.assert_allclose(np.diag(signals@obs.cov@signals.T),1.,atol=1.e-8)
    mask = (obs.wave>=4.50)&(obs.wave<=5.)
    saved,ranks = [],[]
    for n,tol in ((192,None),(384,1.e-10)):
        def score(obj):
            p,z = stellar(y,obs,obj,signals,n)
            return p,z,logsumexp(p,axis=1)
        lp,pred,total = score(op)
        def part(obj):
            p,_,m = score(obj)
            np.testing.assert_allclose(p[:,:,1],lp[:,:,1],rtol=0.,atol=1.e-7)
            return m[:,0]-m[:,1]-.5*obj.rank*np.log(2.*np.pi)
        detail = total[:,0]-total[:,1]-.5*op.rank*np.log(2.*np.pi)
        np.testing.assert_allclose(detail,[r["extra"] for r in x.values()],atol=1.e-6,rtol=0.)
        args = {} if tol is None else dict(rtol=tol)
        a,b = (Conditional(obs.cov,op.bins,m,**args) for m in (mask,~mask))
        ranks.append([a.rank,op.rank-b.rank])
        rows = {"detail":detail,"band_first":part(a),"band_last":detail-part(b)}
        for i,key in enumerate(["raw",*keep]):
            v = value[i:i+1]
            m = pred[:,:,i:i+1]
            if i==0:
                check = (np.exp(lp[:,:,1]-total[:,1,None])*(v-m[:,:,0])).sum(1)
                np.testing.assert_allclose(check,[r["lines"]["CO"]["residual"] for r in x.values()],
                                           atol=1.e-6,rtol=0.)
            for j,name in enumerate(("last","first")):
                opts = {} if j else dict(keep=[],from_full=True)
                rows[key+"_"+name] = np.array([
                    (1 if j else -1)*update(f,v,s,np.eye(1),**opts).log_change
                    for f,s in zip(lp[:,:,j],m,strict=True)])
        saved.append(rows)
    assert ranks[0]==ranks[1]
    error = max(abs(saved[0][k]-v).max() for k,v in saved[1].items())
    assert error<1.e-6,error
    print(ranks,error,flush=True)
    table = {k:dict(zip(x,v.tolist(),strict=True)) for k,v in saved[1].items()}
    target.with_name("scores.json").write_text(json.dumps(dict(
        scores=table,error=error,rank=ranks[0]),allow_nan=False))
    target.write_text(json.dumps(dict(summary="Contribution of the CO region and line patterns to G395H prediction with two CO profiles. All visits were previously inspected.")))


if __name__=="__main__":
    run()
