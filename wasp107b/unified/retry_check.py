"""Exercise a forced retry with the additional parameters of combined fits."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from model import START
from solve import fit_case, STEP

engine = SimpleNamespace(slope=0.)
obs = SimpleNamespace(data=np.zeros(2),residual=lambda y:y)
tests = {}
for n in (24,27):
    free = np.array([0,n-1])
    steps = np.r_[STEP,np.ones(n-len(STEP))]
    p = np.r_[START,np.zeros(n-len(START))]
    target = p[free]+.4*steps[free]
    def parameters(x,obs):
        return x,free,x-steps,x+steps
    def forward(*args):
        return lambda x:(x[free]-target)/steps[free]
    trial = SimpleNamespace(forward=forward,parameters=parameters)
    sol,_ = fit_case("retry"+str(n),engine,{},510.,obs,trial,[p],
                     maxeval=1,steps=steps)
    assert sol.status>0 and sol.nfev>1 and sol.cost<1.e-12
    np.testing.assert_allclose(sol.p[free],target,atol=1.e-6,rtol=0.)
    tests[n] = sol.cost

out = Path(os.environ["MCEG_RESULT"])
out.with_name("retry.json").write_text(json.dumps(tests))
out.write_text(json.dumps(dict(summary="Extended fit scales retained on a forced second optimization for both parameter lengths.")))
