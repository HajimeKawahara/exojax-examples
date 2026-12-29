"""Marginal likelihoods of the saved projections under alternative visit errors."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from averaging import choices, columns, estimate, summarize
from marginal import LABELS
from passbands import U


def read(job,name):
    return json.loads((U/job/(name+".json")).read_text())


def run(source,noise,*jobs):
    dest = Path(os.environ["MCEG_RESULT"])
    s = read(source,"reference")
    assert s["labels"]==LABELS
    a = dict(np.load(U/source/"draws.npz"))
    pi = a["pi"][a["take"]]
    raw = columns(a["y"],False,False)
    laws = {k:d for k,d,_ in choices(raw[:,:,:,0]-raw[:,:,:,1])}
    baseline = a["lw"]+s["log_z"]
    for j,law in enumerate(("Edge","Transfer","Quoted")):
        laws[law] = baseline[:,3*j]-baseline[:,0]
    cases = {"native":baseline[:,0],"means":baseline[:,1]}
    for job in jobs:
        view = read(job,"contrast")
        assert view["source"]==source
        with np.load(U/job/"weights.npz") as g:
            np.testing.assert_array_equal(g["take"],a["take"])
            for name,tests in view["tests"].items():
                for op,j in (("remove",0),("add",1)):
                    key = op+"_"+name
                    r = tests[op]
                    w = g[key]
                    z = s["log_z"][j]+r["log_change"]
                    np.testing.assert_allclose(summarize((w+z)[:,None]).ess,r["ess"],rtol=1.e-8)
                    cases[job.removeprefix(source[:-3])+"/"+key] = w+z
    table = np.stack(list(cases.values()),axis=1)
    check = read(noise,"estimates")["entries"][source]["results"]
    output = {}
    for law,d in laws.items():
        m = table+d[:,None]
        q = summarize(m)
        _,cov = estimate(m+np.log(pi[:,None]),pi)
        if law in ("Edge","Transfer","Quoted"):
            ix = [LABELS.index(law+"-"+k) for k in ("native","means")]
            ref = baseline[:,ix]
            np.testing.assert_allclose(m[:,:2],ref,atol=1.e-6,rtol=0.)
        else:
            ref = [check[law+"-"+k]["log_z"] for k in ("native","means")]
            np.testing.assert_allclose(q.log_z[:2],ref,atol=1.e-7,rtol=0.)
        output[law] = {k:dict(z=q.log_z[i],ess=q.ess[i],peak=q.peak[i],sd=np.sqrt(cov[i,i]))
                       for i,k in enumerate(cases)}
        print(source,law,np.round(q.log_z[:2],4),flush=True)
    result = dict(source=source,model=s["model"],sets=jobs,results=output)
    dest.with_name("views.json").write_text(json.dumps(result))
    dest.write_text(json.dumps(dict(summary="Use log integrals only between molecules with the same retained directions and errors. Conditional selection errors do not include missing modes.")))


if __name__=="__main__":
    run(*sys.argv[1:])
