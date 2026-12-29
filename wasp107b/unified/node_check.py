"""Reproduce archived stellar integrals and inspect convergence on selected spectra."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from band_forecast import estimate, summarize, visit
from common import COMMON, U, VISITS, measurements, previous, read, selected
from odds_table import supported


def observed(y, obs, order):
    if order==1536:
        # The rank-eight color reconstruction failed its tolerance at this order.
        from marginal import likelihood
        direct = likelihood(order,svd=False,common=True)
        return np.stack([np.asarray(direct(s)) for s in y])
    edge = selected("Edge")
    extra = sum(visit(y,edge.ix[k],edge.obs[k],order=order)[0] for k in VISITS[1:])
    return np.stack([visit(y,i,v,order=order)[0]+extra for v,i in obs],axis=1)


def audit(job,obs,pilot=False):
    ref = read(job,"reference")
    labels = ref["labels"]
    with np.load(U/job/"draws.npz") as a:
        n = len(a["p"])
        ii = np.linspace(0,n-1,71,dtype=int) if pilot else np.arange(n)
        y = a["y"][ii]
        target = a["ll"][ii]
        logw = a["lw"][ii]
        pi = a["pi"][a["take"][ii]]
    keys = [k for k in COMMON if k in labels]
    assert len(keys) in (3,len(COMMON))
    take = [labels.index(k) for k in keys]
    main = [COMMON.index(k) for k in keys]
    low = observed(y,obs,96)
    saved = abs(low[:,main]-target[:,take]).max()
    assert saved<1.e-6,(job,saved)
    dense = observed(y,obs,192)
    change = abs(dense-low)
    i,j = np.unravel_index(change.argmax(),change.shape)
    high = np.unique(np.r_[change.argmax(0),np.flatnonzero(change.max(1)>=1.e-6)])
    if pilot:
        high = np.arange(len(ii))
    refined = dense.copy()
    steps = {}
    idx = high
    for order in (384,768,1536):
        test = observed(y[idx],obs,order)
        differences = abs(test-refined[idx])
        ii2,jj = np.unravel_index(differences.argmax(),differences.shape)
        err = differences.max()
        steps[order] = dict(cases=len(idx),error=err,row=int(ii[idx[ii2]]),key=COMMON[jj],
                            hits=int((differences>=1.e-6).sum()))
        refined[idx] = test
        if order==384:
            second = abs(refined-dense)
        if err<1.e-6 or pilot:
            break
        idx = idx[np.unique(np.r_[differences.argmax(0),
                                 np.flatnonzero(differences.max(1)>=1.e-6)])]
    z = labels.index("Edge-native")
    offset = (logw[:,z]+ref["log_z"][z]-target[:,z])[:,None]
    result = dict(saved=saved,first=change.max(),main=change[:,main].max(),second=steps[384]["error"],
                  cases=len(ii),checked=len(high),row=int(ii[i]),key=COMMON[j],steps=steps,
                  native_weight=np.exp(logw[i,z]),over=int((change>=1.e-6).sum()))
    print(job,result,flush=True)
    assert err<1.e-6,(job,err)
    if not pilot:
        if labels==COMMON:
            table = np.stack([ref[k] for k in ("log_z","ess","peak","error")],axis=1)
        else:
            model = ref["model"]
            old = previous(model if model!="gas" else "noCH4","uTableAll")
            table = np.stack([old[model][job][k] for k in COMMON])
        rows = []
        for ll in (low,dense,refined):
            t,c = estimate(offset+ll+np.log(pi[:,None]),pi)
            v = summarize(t)
            rows.append(np.stack((v.log_z,v.ess,v.peak,np.sqrt(c.diagonal())),axis=1))
        np.testing.assert_allclose(rows[0],table,atol=1e-6,rtol=1e-7)
        delta = np.maximum(abs(rows[1]-rows[0]),abs(rows[2]-rows[0]))
        post = offset+low-rows[0][:,0]
        def mass(diff):
            # Each change is weighted on its own measurement.
            return np.where(diff>=1.e-6,np.exp(post),0.).sum(0).tolist()
        result.update(delta_max=delta.max(0).tolist(),labels=COMMON,
                      log_worst_weight=post[i,j],mass_first=mass(change),
                      mass_second=mass(second),
                      final_changes=(rows[2][:,0]-rows[0][:,0]).tolist(),
                      worst_weight=np.exp(offset[i,0]+low[i,j]-rows[0][j,0]),
                      log_changes=(rows[1][:,0]-rows[0][:,0]).tolist())
        print(job,"maximum changes",result["delta_max"],flush=True)
        assert delta[:,0].max()<1.e-6
        for row in rows[1:]:
            assert [supported(x) for x in table]==[supported(x) for x in row]
    return result


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    obs = measurements()
    tests = {}
    for job in sys.argv[1:]:
        tests[job] = audit(job,obs)
        out.with_name("nodes.json").write_text(json.dumps(tests,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Retain individual finite-order differences. Check stellar quadrature convergence and reconstructed evidence weights on all selected states.")))
