"""Future SOSS design sensitivity to stellar uncertainty using forecasts only."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky,solve_triangular
from scipy.special import ndtr,ndtri

from forecast import ROOT
from observing import margin
from transport import critical,remove,K
from visits import BANDS,forecast,geometry,rebin,select,variants


def run(pair):
    band = "SOSS"
    e,n,m,x = forecast(band)
    t = dict(edges=e,names=n,spectra=x)
    variants(band,t)
    grid = geometry(band,e)
    w = grid.mean(0)
    a,b = select(t,pair,grid)
    axes,v,laws,r = critical(w,np.full_like(w,BANDS[band][-1]),a,b,BANDS[band][2])
    af,bf = select(dict(edges=e,names=t["fine_names"],spectra=t["finer"][:,:,None]),pair,grid)
    ratio = rebin(dict(edges=e,spectra=t["spots"]),grid)
    design = {}
    for label,settings in [("clean",[]),("small",[(0,.025),(1,.05)]),
            ("expanded",[(0,f) for f in (.025,.05,.075,.1)]+[(1,f) for f in (.05,.10,.20)])]:
        def expand(spec):
            return np.column_stack([spec]+[spec/(1.+f*(ratio[:,i:i+1]-1.)) for i,f in settings])
        left = expand(np.column_stack([a,af]))
        right = expand(np.column_stack([b,bf]))
        choice = {"frozen":axes[:,0]}
        distances = {}
        for law in ("broad","correlated"):
            root = cholesky(laws[law],lower=True)
            white = lambda q:solve_triangular(root,q,lower=True)
            def coords(x):
                return remove(white(v),white(x-left[:,:1]))
            u,z = coords(right),coords(left)
            distances[law] = np.min(np.linalg.norm(u[:,:,None]-z[:,None,:],axis=0))
            try:
                direction,gap = margin(u,z)
                choice[law] = solve_triangular(root.T,direction,lower=False)
            except AssertionError:
                continue
        rows = {}
        for key,h in choice.items():
            np.testing.assert_allclose(h@v,0.,atol=1.e-9)
            sd = np.array([np.sqrt(h@c@h) for c in laws.values()])
            separation = min(h@right)-max(h@left)
            d = separation/max(sd)
            power = ndtr((separation-K*max(sd))/sd).min()
            count = int(np.ceil(((K+ndtri(.8))/d)**2)) if d>0. else None
            rows[key] = dict(d=d,power=power,visits=count,axis=h.tolist())
            print(label,key,round(d,4),power,count,flush=True)
        design[label] = dict(single_pair=min(distances.values()),options=rows)
    return design


if __name__=="__main__":
    dest = Path(os.environ["MCEG_RESULT"])
    pair = json.loads((ROOT/"challenge/design.json").read_text())["SOSS"]["pair"].split()
    results = run(pair)
    dest.with_name("planning.json").write_text(json.dumps(results,indent=2))
    dest.write_text(json.dumps(dict(summary="Future SOSS design using model predictions only. Never apply the alternative directions to the reserved observation.",
        metrics={k:dict(value=max(t["power"] for t in v["options"].values()),unit="prospective probability") for k,v in results.items()})))
