"""Refit to four transits, or to the complement of the original suspect intervals."""
from functools import lru_cache
import sys
import json

import numpy as np

from model import START
from passbands import U, Sample, VISITS, WINDOWS
from planet import Planet
from solve import Results, Hypothesis, fit_case

GRID = "410,450,480,510,545,580,630"


@lru_cache
def retained(tag,mode):
    if tag in VISITS:
        return Sample(subset=[k for k in VISITS if k!=tag],level="poly",mode=mode)
    omit = WINDOWS if tag=="previous" else {tag[3:]:WINDOWS[tag[3:]]}
    return Sample(level="poly",omit=omit,mode=mode)


def run(which,grid=GRID,mode="native",stars="0,3400",multi="0",resume=""):
    targets = {
        "visits":VISITS[::-1],
        "regions":["previous",*("gap"+k for k in WINDOWS)],
    }.get(which,which.split(","))
    engine = Planet()
    result = Results()
    saved = json.loads((U/resume/'scores.json').read_text()) if resume else {}
    for t in map(int,grid.split(",")):
        tables = engine.load(t)
        for target in targets:
            obs = retained(target,mode)
            for star in map(int,stars.split(",")):
                tag = f"{target}T{star}_{t}"
                p = np.r_[START,np.zeros(5),-7.,0.,-6.]
                # A second initialization stays independent of excluded depths.
                second = p.copy()
                second[0:10] = [17500.,t,-4.,-1.5,-3.,-1.5,-5.,-4.5,-5.,-4.]
                if star:
                    second[15:20] = [.01,.04,-.03,.05,.03]
                    if target in VISITS:
                        second[15+VISITS.index(target)] = 0.
                hyp = Hypothesis(star=star)
                if tag in saved:
                    row = saved[tag]
                    p = np.asarray(row["p"])
                    y = hyp.forward(engine,tables,t)(p)
                    costs = obs.costs(y)
                    assert costs.keys()==row["chi"].keys()
                    for band,q in costs.items():
                        np.testing.assert_allclose(q,row["chi"][band],atol=1.e-6,rtol=0.)
                sol,spread = fit_case(tag,engine,tables,t,obs,hyp,[p,second] if int(multi) else [p])
                if tag in saved:
                    assert sol.cost<=saved[tag]["cost"]+1.e-5
                if target in VISITS:
                    assert sol.p[15+VISITS.index(target)]==0.
                result.add(tag,obs,sol,spread)
        del tables
    result.save("Nonlinear refits excluding a transit or a set of wavelength intervals. Exploratory predictions only.")


if __name__=="__main__":
    run(*sys.argv[1:])
