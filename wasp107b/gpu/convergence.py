"""Combine the disjoint direct calculations and one-gas line sensitivity tests."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from forecast import ROOT, read
from observations import inputs, total, Observation, means, TARGETS, Conditional, target_mask


def run(*sources):
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    c = total(g,"base")
    obs = Observation(np.zeros(len(c)),c,g["wave"])
    bins = means(g,c)
    target = {k:Conditional(g,c,target_mask(g,k)) for k in TARGETS}
    weak,superfine = {},{}
    for name in sources:
        if name.startswith("weak"):
            checks = json.loads((ROOT/name/"error.json").read_text())
            weak[name] = max(a["norm_bound"] for a in checks.values())
        else:
            y = read(name+"/depths.npz")
            assert not superfine.keys()&y.keys()
            superfine.update(y)
    assert len(weak)==7
    fine = read("fineIso/depths.npz")
    assert fine.keys()==superfine.keys()
    np.savez(dest.with_name("depths.npz"),**superfine)
    table = {}
    for key,value in superfine.items():
        d = value-fine[key]
        norm = np.linalg.norm(obs.white(d))
        table[key] = dict(grid=norm,with_line_budget=norm+sum(weak.values()),
                          binned=np.linalg.norm(bins.white(bins.observe(d))),
                          max_ppm=np.max(abs(d)),**{k:np.linalg.norm(v.white(v.project(d))) for k,v in target.items()})
        print(key,"raw",norm,"combined",table[key]["with_line_budget"],flush=True)
    worst = max(x["with_line_budget"] for x in table.values())
    report = dict(states=table,weak=weak,line_budget=sum(weak.values()),maximum=worst,passed=bool(worst<.3))
    dest.with_name("check.json").write_text(json.dumps(report,indent=2))
    dest.write_text(json.dumps(dict(summary="Combined direct grid differences with the sum of the line-cut sensitivity maxima.",
                      metrics=dict(worst=dict(value=float(worst),unit="noise norm")))))


if __name__=="__main__":
    run(*sys.argv[1:])
