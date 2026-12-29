"""Predict the same Q means with different information at other wavelengths."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import logsumexp

from band_forecast import deleted_blocks
from branch import Conditional, SETS, conditional, layout, read, spec, U, visit, WINDOWS
from odds_table import supported


def run(table,*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    v = spec("means")
    ix = layout()[0]["G395H"][obs.mask]
    lo,hi = WINDOWS["core"]
    core = (v.wave>=lo)&(v.wave<=hi)
    q = (obs.wave>=lo)&(obs.wave<=hi)
    b = op.bins[core]
    other = op.bins[~core]
    assert core.sum()==23 and q.sum()==112 and not other[:,q].any()
    def omitted(x,mask):
        d, = deleted_blocks(x.data,np.zeros((len(mask),0)),x.L,[np.flatnonzero(mask)])
        return d.covariance
    direct = {"means":omitted(v,core),"outside_core":b[:,q]@omitted(obs,q)@b[:,q].T}
    summaries = read(table,"interaction")
    states = {t["source"]:t for t in (read(j,"branch") for j in jobs)}
    params,by = {},{}
    for s in states:
        a = dict(np.load(U/s/"draws.npz"))
        i = read(s,"reference")["labels"].index("Edge-means")
        params[s] = a["p"],a["y"],a["lw"][:,i]+states[s]["data"]["means"][0]

    def score(t):
        x = SimpleNamespace(data=t@obs.data,white=lambda z:z,project=csr_matrix(t))
        return {s:visit(y,ix,x)[0] for s,(_,y,_) in params.items()}

    base = score(op.bin_operator)
    result = {}
    for k in ("means",*SETS):
        name = "without" if k=="means" else "no_"+k
        if k=="means":
            c = np.linalg.cholesky(v.cov[np.ix_(~core,~core)])
            t = np.linalg.solve(c,other)
        else:
            lo,hi = WINDOWS[k.removeprefix("outside_")]
            mask = (obs.wave>=lo)&(obs.wave<=hi)
            sub = Conditional(obs.cov,other,~mask if k=="outside_core" else mask)
            t = np.vstack((sub.bin_operator,sub.T))
        cross = b@obs.cov@t.T
        cov = b@obs.cov@b.T-cross@cross.T
        L = np.linalg.cholesky(cov)
        if k in direct:
            np.testing.assert_allclose(cov,direct[k],rtol=1.e-10,atol=1.e-6)
        norm = -np.log(L.diagonal()).sum()-.5*len(b)*np.log(2*np.pi)
        rows = {}
        scores = score(t)
        for s,(p,_,m) in params.items():
            d = states[s]["data"]
            z = m+scores[s]-base[s]
            weights = np.exp(z-logsumexp(z))
            assert states[s]["ranks"][name]==len(t)
            np.testing.assert_allclose([logsumexp(z),1./(weights@weights),weights.max()],
                                       d[name][:3],atol=1.e-6,rtol=0.)
            vals = np.c_[p[:,1],p[:,5]-p[:,3],10.**p[:,6,None]*1.e6>np.array([.03,.1,1.])]
            median = np.quantile(p[:,6],.5,method="inverted_cdf",weights=weights)
            rows[s] = dict(logpdf=norm+d[k][0]-d[name][0],support=supported(d[k]) and supported(d[name]),
                           log_methane=float(median),means=(weights@vals).tolist())
        result[k] = dict(norm=norm,rows=rows)
        print(k,round(norm,4),[round(r["logpdf"],3) for r in rows.values()],flush=True)
        if k=="means":
            continue
        ref = summaries[k]
        if "pooled" not in ref:
            continue
        def pooled(key,prior,keep):
            d = [states[s]["data"] for s in keep]
            return result[key]["norm"]+logsumexp([x[key][0] for x in d])-logsumexp([x[prior][0] for x in d])
        by[k] = np.array([[pooled("means","without",g),pooled(k,name,g)] for g in ref["kept"]])
        np.testing.assert_allclose(by[k][0]-by[k][1],ref["pooled"][:2],atol=1.e-6,rtol=0.)
        result[k]["paired"] = by[k].tolist()

    out.with_name("predictions.json").write_text(json.dumps(result,allow_nan=False,default=lambda x:x.tolist()))
    out.write_text(json.dumps(dict(summary="Predict the same 23 Q means on Edge. Restore the conditional density normalizers and examine the training atmospheres.")))


if __name__=="__main__":
    run(*sys.argv[1:])
