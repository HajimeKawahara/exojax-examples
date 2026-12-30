"""Balance the forecast and follow-up proposals on their common unit prior."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from coverage_check import density, load
from detail import Detail, paired
from measure import CASES
from posterior import draws
from run import WORK, digest
from score import table
from sensitivity import opened


def balance(model,books,p,base):
    """Use post-exploration counts from each design, separately for G and GS/GSM."""
    result = np.full_like(base,-np.inf)
    for col in (0,1):
        runs = [load(b["proposal"][col],model) for b in books]
        idx = np.flatnonzero(np.isfinite(base[:,col]))
        points = np.concatenate([r[1] for r in runs])
        np.testing.assert_allclose(base[idx,col],np.concatenate([r[2] for r in runs]),atol=1.e-8,rtol=0.)
        assert len(np.unique(points,axis=0))==len(idx)
        start = 0
        for b,r in zip(books,runs):
            file = WORK/b["proposal"][col]/f"{model}.npz"
            stop = start+len(r[1])
            with np.load(file) as f:
                np.testing.assert_array_equal(f["p"],p[idx[start:stop]])
            start = stop
        total = np.logaddexp.reduce([density(r[0],points) for r in runs])
        assert np.all(-total<=base[idx,col]+1.e-8)
        result[idx,col] = -total
    result[:,2] = result[:,1]
    return result


def pool(first,second):
    out = Path(os.environ["W39_JOB"])
    _,t = opened()
    d = Detail(t)
    sources = [first,second]
    info = [json.loads((WORK/s/"replay.json").read_text()) for s in sources]
    book,detail = {},[]
    for model in info[1]:
        a,b = [x[model] for x in info]
        assert a["options"]==b["options"]
        p,base,mu,ll,run = draws(sources,model)
        base += np.log(2.)
        mixed = balance(model,[a,b],p,base)
        pred = d.log_update(t["yG"],mu[:,:len(d.e)])
        for j,name in enumerate([*sources,out.name]):
            ix = run==j if j<2 else np.ones(len(p),bool)
            est = paired(base[ix] if j<2 else mixed,ll[ix],pred[ix])
            for k,case in enumerate(CASES):
                ids = [k,k+3]
                detail.append((model,case,name,*est.log_z[ids],*est.ess[ids],*est.peak[ids]))
        file = out/f"{model}.npz"
        np.savez(file,p=p,log_base=mixed,pred=mu,ll=ll)
        book[model] = dict(sha256=digest(file),proposal=a["proposal"]+b["proposal"],parts=sources,
            options=a["options"],n=len(p),z=est.log_z[:3].tolist(),ess=est.ess.tolist(),peak=est.peak.tolist())
        print(model,np.round(est.log_z,2),np.round(est.ess),flush=True)
    table(out,"balance.csv","model case design lnZ_B lnZ_N ess_B ess_N peak_B peak_N",detail)
    (out/"replay.json").write_text(json.dumps(book,indent=2))


if __name__=="__main__":
    pool(*sys.argv[1:])
