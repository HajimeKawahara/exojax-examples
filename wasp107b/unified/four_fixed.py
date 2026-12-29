"""Rebuild local derivatives of the original fits at a prescribed temperature."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from carbon import Sulfur
from errors import selected
from model import START, SCALE
from prune import model
from solve import STEP, U, Results
import retrieval


def run(job,screen):
    path = Path(os.environ["MCEG_RESULT"])
    fit = Results()
    data = json.loads((U/job/"scores.json").read_text())
    cases = json.loads((U/screen/"rows.json").read_text())
    chosen = [k.split("/")[1] for k,v in cases.items() if v["passes"]]
    engine = Sulfur()
    retrieval.SCALE = STEP
    jac = {}
    with np.load(U/job/"fits.npz") as archive:
        for temp in sorted({k.split("_")[-1] for k in chosen}):
            grids = engine.load(int(temp))
            for key in sorted(k for k in chosen if k.endswith("_"+temp)):
                family = key.rsplit("_",1)[0]
                law,tag = family[5:].split("-full")
                obs = selected(law+"-full")
                row = data[key]
                p,free = np.array(row["p"]),np.array(row["free"])
                assert p[1]==int(temp) and 1 not in free
                gas,layers = model(engine,tag)
                fn = gas.forward(engine,grids,int(temp),layers)
                y = archive[key+"_y"]
                np.testing.assert_allclose(fn(p),y,rtol=0.,atol=1.e-5)
                def loss(x):
                    return np.r_[obs.residual(fn(x)),(x[10:12]-START[10:12])/SCALE[10:12],0.]
                r = loss(p)
                np.testing.assert_allclose(r@r,row["cost"],rtol=0.,atol=1.e-5)
                name = family+"T"+temp+"_"+temp
                s = retrieval.Fit(p,y,free,retrieval.jacobian(loss,p,free,delta=5.e-5),
                    float(r[:-3]@r[:-3]),float(r[-3:]@r[-3:]),0,row["optimality"],row["status"])
                fit.add(name,obs,s,row["spread"])
                jac[path.parent.name+"/"+name] = retrieval.jacobian(loss,p,free,delta=1.e-5)
                print(name,s.cost,flush=True)
            del grids
    assert len(fit.scores)==len(chosen)
    np.savez(path.with_name("jac.npz"),**jac)
    fit.save("Fixed-temperature controls. Jacobians recomputed at archived solutions, with zero new optimization steps.")


if __name__=="__main__":
    run(*sys.argv[1:])
