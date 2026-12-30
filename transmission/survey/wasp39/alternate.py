"""Fit matched three-column products and the shared stellar nuisance in GS."""
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from methods.shared_evidence.integrals import summarize
from scipy.special import logsumexp

from extraction import match, product
from measure import bins
from noise import Noise, joint
from posterior import draws, MODELS
from run import WORK
from score import table
from sensitivity import opened

CROSSED = ("TadaFitErr","FitTadaErr")


class Alternative:
    """Use the same approximate pixel response for each matched product."""
    def __init__(self, t, name):
        if name not in ("stellar","Tada","Fit","Fixed",*CROSSED):
            raise ValueError(name)
        self.shared = name=="stellar"
        self.project = None
        self.n = len(t["yG"])
        self.stop = self.n+len(t["yS"])
        self.s = Noise(t,"S")
        self.ys = t["yS"]
        if not self.shared:
            with ZipFile(WORK/"carter.footer") as archive:
                data = product(archive,"Fixed" if name=="Fixed" else "Fit","bins_scale1")
            keep,self.project,sigma = match(t,data)
            g = {k:v[keep] for k,v in data.items()}
            if name in ("Tada","TadaFitErr"):
                g["yG"] = self.project@t["yG"]
            if name in ("Tada","FitTadaErr"):
                g["eG"] = sigma
            _,g["B"] = bins(g["wG"],g["eG"],g["det"])
        else:
            g = t
        self.yg = g["yG"]
        self.ops = Noise(g,"G",g["B"]),Noise(g,"G")

    def __call__(self,g,s):
        if self.project is not None:
            g = (self.project@g.T).T
        r = g-self.yg
        extra = self.s(s-self.ys)
        return np.column_stack([joint([op(r),extra],self.shared)[:,1] for op in self.ops])

    def batch(self,pred):
        return self(pred[:,:self.n],pred[:,self.n:self.stop])


def result(ll,base,run):
    mass = base[:,None]+ll
    est = summarize(mass)
    return dict(z=est.log_z.tolist(),ess=est.ess.tolist(),peak=est.peak.tolist(),
                rep=[logsumexp(mass[run==j],axis=0).tolist() for j in np.unique(run)])


def report(out,estimates):
    rows = []
    for name,models in estimates.items():
        a = models["all"]
        for m,b in models.items():
            if m=="all":
                continue
            odds = np.subtract(a["z"],b["z"])
            update = odds[1]-odds[0]
            span = np.ptp(np.diff(np.subtract(a["rep"],b["rep"]),axis=1))
            ess = min(a["ess"]+b["ess"])
            peak = max(a["peak"]+b["peak"])
            stable = ess>=200 and peak<=.05 and span<=max(.5,.1*abs(update))
            rows.append((name,m,*odds,update,ess,peak,span,stable))
    table(out,"effects.csv","product gas lnK_B lnK_N update min_ess peak replicate_span stable",rows)
    (out/"estimates.json").write_text(json.dumps(estimates,indent=2))


def check(*jobs):
    out = Path(os.environ["W39_JOB"])
    _,t = opened()
    fits = {k:Alternative(t,k) for k in ("stellar","Tada","Fit","Fixed",*CROSSED)}
    stats = {k:{} for k in fits}
    source = [json.loads((WORK/j/"replay.json").read_text()) for j in jobs]
    for m in MODELS:
        use = [j for j,b in zip(jobs,source) if m in b][-2:]
        _,base,mu,_,run = draws(use,m)
        wide = np.isfinite(base[:,1])
        x = mu[wide]
        for name,fit in fits.items():
            l = np.vstack([fit.batch(x[k:k+256]) for k in range(0,len(x),256)])
            stats[name][m] = result(l,base[wide,1],run[wide])
        print(m,len(x),flush=True)
    report(out,stats)


if __name__=="__main__":
    check(*sys.argv[1:])
