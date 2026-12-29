"""Apply the fixed conditional line measurements to already computed spectra."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2

from detail import conditional, layout, U
from orthogonal import clean


def test(*jobs):
    output = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    names,w,c,_,_ = clean(obs,op)
    ix = layout()[0]["G395H"][obs.mask]
    cov = c[:8,:8]
    basis = np.linalg.solve(cov,c[:8,:11])
    np.testing.assert_allclose(basis.T@w[:8],w[:11],atol=1.e-10)
    rng = np.random.default_rng(1507834)
    counts = 1000000
    maximum = np.empty(counts)
    for j in range(0,counts,50000):
        sim = rng.multivariate_normal(np.zeros(8),cov,50000)
        maximum[j:j+50000] = np.max(abs(sim@basis),axis=1)
    maximum.sort()
    stats = {}
    for job in jobs:
        dense = (U/job/"forecasts.npz").exists()
        source = "forecasts" if dense else "fits"
        with np.load(U/job/(source+".npz")) as f:
            meta = {} if dense else json.loads((U/job/"scores.json").read_text())
            for label in (f.files if dense else meta):
                y = f[label if dense else label+"_y"]
                r = w[:11]@(obs.data-y[ix])
                np.testing.assert_allclose(r[:8]@basis,r,atol=1.e-8)
                q = float(r[:8]@np.linalg.solve(cov,r[:8]))
                p = chi2.sf(q,8)
                j = np.argmax(abs(r))
                tail = (counts+1-np.searchsorted(maximum,abs(r[j])))/(counts+1.)
                stats[job+"/"+label] = dict(q=q,joint=p,z=r.tolist(),peak=names[j],
                           maximum=tail,ok=bool(min(p,tail)>.05))
    assert all(np.isfinite(row["q"]) for row in stats.values())
    data = dict(names=names[:11],n=counts,threshold=maximum[int(.95*counts)],tests=stats)
    print(names[:11],len(stats),data["threshold"],flush=True)
    output.with_name("tests.json").write_text(json.dumps(data))
    output.write_text(json.dumps(dict(summary="Line discrepancies for specified atmospheres. Eight fixed coordinates and the maximum over eleven correlated directions. Selected diagnostic on used data.")))


if __name__=="__main__":
    test(*sys.argv[1:])
