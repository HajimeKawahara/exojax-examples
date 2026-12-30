"""Exercise the real grid with synthetic measurements and nonlinear model mixtures."""
from pathlib import Path
import os

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import logsumexp
from methods.conditional_spectra.conditional import Conditional
from methods.contrast_update.contrasts import update
from detail import Detail, paired
from likelihood import Binned, OFFSET, training
from measure import bins


def direct(y, mu, sigma, block):
    u = (np.unique(block)[:,None] == block).astype(float)
    root = cholesky(np.diag(sigma**2)+OFFSET**2*(u.T@u), lower=True)
    z = solve_triangular(root, (y-mu).T, lower=True)
    return -.5*(z*z).sum(0)


def check():
    rng = np.random.default_rng(9034)
    t = training()
    n = 23
    e, det = t["eG"], t["det"]
    x = np.arange(len(e))
    g = 220*np.sin(.37*x) + rng.normal(size=(n,len(e)))*30
    y = g[0]+rng.normal(size=len(e))*e + np.where(det,85.,-150.)
    baseline = rng.normal(size=n)-3
    native = direct(y, g, e, det)
    aux = []
    for b in "SM":
        s = t["e"+b]
        t["y"+b] = rng.normal(size=len(s))*s
        m = rng.normal(size=(n,len(s)))*15.
        aux.append(m)
    full = np.cumsum(np.stack([native]+[direct(t["y"+b],m,t["e"+b],np.zeros(m.shape[1]))
                                        for b,m in zip("SM",aux)],axis=1),axis=1)
    lines = ["scheme,max_log_update_error,max_log_evidence_error,max_depot_error"]
    for res, phase in ((100,0.),(300,0.),(600,0.),(300,.5),(0,0.)):
        j, a = bins(t["wG"], e, det, res, phase)
        data = dict(t,j=j,B=a,yB=a@y,eB=np.sqrt((a*a)@e**2))
        d, fit = Detail(data), Binned(data)
        ll = np.stack([fit(vals) for vals in zip(g,*aux)])
        gain = d.log_update(y,g)
        est = paired(baseline,ll,gain)
        err = np.max(np.abs((full-ll)-(gain-.5*(d(y)@d(y)))[:,None]))
        z = logsumexp(baseline[:,None]+full,axis=0)
        dz = np.max(np.abs(est.log_z[3:]-.5*(d(y)@d(y))-z))
        # One independent reference basis per disjoint bin also eliminates a constant offset.
        reference = np.zeros(n)
        for k in range(len(a)):
            sl = j == k
            op = Conditional(np.diag(e[sl]**2),a[k,sl][None,:])
            if op.rank:
                cy = op.T@y[sl]
                cp = g[:,sl]@op.T.T
                reference += cp@cy-.5*(cp**2).sum(1)
        cond = np.max(np.abs(reference-gain))
        if res == 300 and phase == 0.:
            # Single matched direction using the existing ExoDepot update.
            f = d(g[1]-g[2])
            f /= np.linalg.norm(f)
            a1 = update(est.log_weights[:,0], [d(y)@f], (d(g)@f)[:,None], np.eye(1))
            w = est.log_weights[:,0]-.5*((d(g)-d(y))@f)**2
            np.testing.assert_allclose(a1.log_weights,w-logsumexp(w),atol=1.e-10,rtol=0.)
        assert max(err,dz,cond) < 1.e-8
        lines.append(f"R{res}p{phase},{err:.5g},{dz:.5g},{cond:.5g}")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    result = check()
    print(result, end="")
    if "W39_JOB" in os.environ:
        (Path(os.environ["W39_JOB"])/"check.csv").write_text(result)
