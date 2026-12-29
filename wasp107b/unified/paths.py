"""Sensitivity of omission scores to explicit abundance and temperature grids."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from passbands import U
from trial import digest

assert digest(U/"depot/methods/shared_evidence/integrals.py")=="ecf6b52f196c9a8f70cb280546b8df2a50ee8c8d2a98b6dcb949d79204286a27"
sys.path.insert(0,str(U/"depot"))
from methods.shared_evidence.integrals import summarize


def compare(rows):
    temperatures = np.array([next(iter(row.values()))["p"][1] for row in rows])
    grid = sorted(map(float,rows[0]))
    assert all(sorted(map(float,row))==grid for row in rows)
    assert grid[0]==-30 and len(np.unique(temperatures))==len(rows)
    values = [[row[str(x)] for x in grid] for row in rows]
    def field(name):
        return np.array([[s[name] for s in r] for r in values])
    train = field("cost")
    fixed = field("fixed_q")
    local = field("local_logp")
    logx = np.asarray(grid)
    # Profile weights describe a sensitivity calculation with plug-in
    # nuisance fits. No marginal evidence for physical chemistry is assumed.
    def mix(mask):
        x = logx[mask]
        width = np.ones(len(x))
        if len(x)>1:
            edge = np.r_[x[0],.5*(x[1:]+x[:-1]),x[-1]]
            width = np.diff(edge)
        w = (-.5*train[:,mask]+np.log(width)).ravel()
        logp = np.stack((-.5*fixed[:,mask].ravel(),local[:,mask].ravel()),axis=1)
        scores = summarize(w[:,None]+logp).log_z-summarize(w[:,None]).log_z
        return scores
    null = mix(logx==-30)
    record = {}
    for label,mask in [("broad",logx>-20),("weak",(logx>-20)&(logx<=-7.)),
                       ("interior",(logx>=-7.)&(logx<=-5.))]:
        record[label] = (mix(mask)-null).tolist()
    best = np.unravel_index(train.argmin(),train.shape)
    near = train-train.min()<=4.
    x = np.broadcast_to(logx,train.shape)
    lo,hi = x[near].min(),x[near].max()
    full = train+fixed
    best_all = np.unravel_index(full.argmin(),full.shape)
    sensitivities = {}
    for key,lp in [("fixed",-.5*fixed),("local",local)]:
        delta = lp-lp[:,[0]]
        sensitivities[key] = [delta[near].min(),delta[near].max()]
    return dict(temperatures=temperatures.tolist(),grid=grid,train=train.tolist(),
                fixed=fixed.tolist(),local=local.tolist(),mixture_gain=record,near_gain=sensitivities,
                best_training=[temperatures[best[0]],logx[best[1]]],near_training=[lo,hi],
                best_combined=[temperatures[best_all[0]],logx[best_all[1]]],
                gap_to_null=train[:,0].min()-train.min(),
                maximum_optimality=field("optimality").max())


def run(*jobs):
    dest = Path(os.environ["MCEG_RESULT"])
    data = [json.loads((U/job/"path.json").read_text()) for job in jobs]
    result = {}
    for view in data[0]:
        result[view] = compare([q[view] for q in data])
        print(view,result[view]["best_training"],result[view]["mixture_gain"],flush=True)
    dest.with_name("summary.json").write_text(json.dumps(result))
    dest.write_text(json.dumps(dict(summary="Profile-weighted cross-band predictions. Explore sensitivity across explicit grids of CS2 abundance and temperature.")))


if __name__=="__main__":
    run(*sys.argv[1:])
