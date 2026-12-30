"""Compare structured innovations and marginalization with dense joint solves."""
import os
from pathlib import Path

import numpy as np
from scipy.linalg import block_diag
from methods.conditional_spectra.conditional import Conditional

from likelihood import training
from measure import bins
from noise import Noise, joint, spot


def check():
    t = training()
    rng = np.random.default_rng(397)
    rows = [np.r_[1380:1450],np.r_[50:64],np.r_[4:18]]
    u = {k+b:t[k+b][idx] for b,idx in zip("GSM",rows) for k in "wde"}
    u["det"] = t["det"][rows[0]]
    _,a = bins(u["wG"],u["eG"],u["det"])
    a1 = block_diag(a,np.eye(28))
    r = [rng.normal(size=(17,len(idx)))*u["e"+b] for b,idx in zip("GSM",rows)]
    y = np.column_stack(r)
    out = []
    for rho in (-.1,0.,.25):
        for shared in (False,True):
            ns = [Noise(u,"G",a=k,rho=rho) for k in (None,a)]
            aux = [Noise(u,b)(z) for b,z in zip("SM",r[1:])]
            ll = [joint([n(r[0]),*aux],shared)[:,-1] for n in ns]
            blocks = []
            for b,idx in zip("GSM",rows):
                wave = u["w"+b]
                group = np.r_[0,np.cumsum(np.diff(wave)>1.5*u["d"+b][:-1])]
                det = u["det"] if b=="G" else np.zeros(len(idx))
                e = u["e"+b]
                c = rho**np.abs(np.subtract.outer(idx,idx)) if b=="G" else np.eye(len(idx))
                c = c * (group[:,None]==group) * e[:,None]*e
                blocks.append(c + 200.**2*(det[:,None]==det))
            h = spot(np.concatenate([u["w"+b] for b in "GSM"]))
            cov = block_diag(*blocks)+shared*np.outer(h,h)
            ref = Conditional(cov,a1)
            detail = -.5*np.sum((y@ref.T.T)**2,axis=1)
            errors = [np.max(np.abs(ll[0]-ll[1]-detail))]
            for v,k in zip(ll,(np.eye(y.shape[1]),a1)):
                x = k@y.T
                err = v+.5*np.sum(x*np.linalg.solve(k@cov@k.T,x),axis=0)
                errors.append(np.max(np.abs(err)))
            out.append((rho,int(shared),max(errors)))
            assert max(errors) < 1.e-9
    return "rho,shared,max_absolute_error\n"+"".join(f"{a},{b},{c:.6g}\n" for a,b,c in out)


if __name__ == "__main__":
    result = check()
    print(result,end="")
    if "W39_JOB" in os.environ:
        (Path(os.environ["W39_JOB"])/"check.csv").write_text(result)
