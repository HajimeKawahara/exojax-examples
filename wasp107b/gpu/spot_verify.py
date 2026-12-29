"""Verify the prospective SOSS contrast on mixed, intermediate coverages without data."""
import json
import os
from pathlib import Path

import numpy as np

from forecast import ROOT
from pairs import power,sample
from transport import continuum,kernels,TAIL,LEVEL
from visits import BANDS,forecast,geometry,rebin,select,variants


def run():
    out = Path(os.environ["MCEG_RESULT"])
    pair = json.loads((ROOT/"challenge/design.json").read_text())["SOSS"]["pair"].split()
    controls = json.loads((ROOT/"spotDesign/planning.json").read_text())["expanded"]["options"]
    e,n,m,x = forecast("SOSS")
    t = dict(edges=e,names=n,spectra=x)
    variants("SOSS",t)
    grid = geometry("SOSS",e)
    w = grid.mean(0)
    a,b = select(t,pair,grid)
    af,bf = select(dict(edges=e,names=t["fine_names"],spectra=t["finer"][:,:,None]),pair,grid)
    ratio = rebin(dict(edges=e,spectra=t["spots"]),grid)
    c = kernels(np.full_like(w,BANDS["SOSS"][-1]))
    rng = np.random.default_rng(1077052)
    result = {}
    for key,entry in controls.items():
        h = np.array(entry["axis"])
        np.testing.assert_allclose(h@continuum(w,2),0.,atol=1.e-9)
        sd = max(np.sqrt(h@cov@h) for cov in c.values())
        endpoints = []
        # Independent mixing and a ten-times finer filling factor grid.
        for j in range(41):
            for k in range(41-j):
                f = np.array([j*.0025,k*.005])
                axis = h/(1.+(ratio-1.)@f)
                endpoints.append([max(axis@np.column_stack([a,af])),min(axis@np.column_stack([b,bf])),*f])
        pts = np.array(endpoints)
        high,low = pts[pts[:,0].argmax()],pts[pts[:,1].argmin()]
        d = (low[1]-high[0])/sd
        row = result[key] = dict(grid=len(pts),high=high.tolist(),low=low.tolist(),d=d,training=entry["d"])
        print(key,entry["d"],d,flush=True)
        if key=="broad":
            row["trials"] = {}
            for count in (3,4):
                effect = d*np.sqrt(count)
                positive = sample(effect,TAIL,2000000,rng)
                size = sample(0.,TAIL,2000000,rng)
                row["trials"][count] = dict(analytic=power(effect,TAIL),positive=positive,size=size)
                print(count,row["trials"][count],flush=True)
                if count==4:
                    row["valid"] = bool(min(t["lo"] for t in positive.values())>.80 and
                                    max(t["hi"] for t in size.values())<LEVEL)
    out.with_name("check.json").write_text(json.dumps(result,indent=2))
    out.write_text(json.dumps(dict(summary="Prospective design with intermediate spot fractions. Fixed spectra and synthetic errors. No test on SOSS data.",
             metrics={k:dict(value=r["d"],unit="noise norm") for k,r in result.items()})))


if __name__=="__main__":
    run()
