"""Profile CS2 on a fixed grid with the opposite absorption interval held out."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import block_diag

from carbon import Sulfur
from family import hypothesis, observation
from model import START, SCALE
from passbands import U
from solve import STEP, optimize
from withheld import blocks, deleted_blocks, retrieval


def local_fit(obs,fn,sol,chol,indices):
    def residual(p):
        return np.r_[obs.residual(fn(p)),(p[10:12]-START[10:12])/SCALE[10:12]]
    z = residual(sol.p)
    jac = retrieval.jacobian(residual,sol.p,sol.free)*STEP[sol.free]
    x = block_diag(*obs.remove.values(),np.zeros((2,0)))
    u,s,_ = np.linalg.svd(np.column_stack((jac,x)),full_matrices=False)
    use = s>s[0]*1.e-8
    local = deleted_blocks(chol@z,chol@u[:,use],chol,[indices])[0]
    return dict(fixed_q=z@z-sol.cost,local_q=local.chi2,local_logp=local.logpdf,
                linear_shift=float(np.linalg.norm(u[:,use].T@z)))


def run(temperature,loss="1",views="gapsix,gapfour",grid="-30,-8,-7.5,-7,-6.75,-6.5,-6.25,-6,-5.75,-5.5,-5.25,-5,-4.75,-4.5"):
    t = int(temperature)
    dest = Path(os.environ["MCEG_RESULT"])
    engine = Sulfur()
    tables = engine.load(t)
    src,tag = ("uSOgap","CS2+loss285") if int(loss) else ("uGapCS","CS2")
    trained = json.loads((U/src/"scores.json").read_text())
    case,vertical = hypothesis(engine,tag,3400)
    fn = case.forward(engine,tables,t,vertical)
    full = observation("poly")
    chol = block_diag(*(v.L for v in full.obs.values()),np.eye(2))
    output,predictions = {},{}
    for view in views.split(","):
        train = observation(view)
        key = f"{view}{tag}_{t}"
        seed = np.asarray(trained[key]["p"])
        np.testing.assert_allclose(sum(train.costs(fn(seed)).values()),sum(trained[key]["chi"].values()),atol=1.e-5,rtol=0.)
        ix = list(blocks(full,train,view))[0][1]
        output[view] = {}
        steps = list(map(float,grid.split(",")))
        paths = [sorted(x for x in steps if x>=seed[22]),sorted((x for x in steps if x<seed[22]),reverse=True)]
        for path in paths:
            previous = seed
            for x in path:
                p,free,lo,hi = case.parameters(previous,train)
                p[22] = x
                label = f"{view}_{x}"
                sol = optimize(train,fn,p,free[free!=22],lo,hi,label=label)
                if not sol.status or sol.optimality>5.:
                    p = seed.copy()
                    p[22] = x
                    other = optimize(train,fn,p,free[free!=22],lo,hi,label=label+"retry",maxeval=180)
                    sol = min((sol,other),key=lambda a:a.cost)
                assert sol.status>0 and sol.p[22]==x
                previous = sol.p
                pred = local_fit(full,fn,sol,chol,ix)
                assert pred["fixed_q"]>=0.
                output[view][x] = dict(**pred,cost=sol.cost,p=sol.p.tolist(),status=int(sol.status),
                           optimality=float(sol.optimality))
                predictions[label] = sol.y
                dest.with_name("path.json").write_text(json.dumps(output))
    np.savez(dest.with_name("spectra.npz"),**predictions)
    dest.write_text(json.dumps(dict(summary="Nonlinear abundance and temperature sensitivity of cross-band predictions. Other directions propagated locally. The zero control has log fraction -30.")))


if __name__=="__main__":
    run(*sys.argv[1:])
