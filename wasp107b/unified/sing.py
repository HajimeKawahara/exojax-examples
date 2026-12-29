"""Fit the published carbon and oxygen constraints on the same planet."""
from dataclasses import dataclass
import sys

import numpy as np

from carbon import Sulfur
from family import Family, hypothesis, observation
from refits import PUBLISHED
from solve import Results, best, fit_case

# Table 2 of the extended data, reordered to H2O, CO2, CO, CH4.
ERROR = {"ATMO":([.23,.25,.48,.20],[.22,.29,.28,.22]),
         "NEMESIS":([.25,.34,.87,1.70],[.26,.36,.62,.42])}


@dataclass(frozen=True)
class Constraint(Family):
    retrieval: str = ""
    mode: str = ""

    def ratio(self):
        if self.mode=="corner":
            assert self.retrieval=="NEMESIS"
            return -.27
        co2,co = PUBLISHED[self.retrieval][2:4]
        return co-co2 if self.mode=="ratio" else None

    def forward(self,*args):
        fn = super().forward(*args)
        r = self.ratio()
        if r is None:
            return fn
        def evaluate(p):
            q = p.copy()
            q[5] = q[4]+r
            return fn(q)
        return evaluate

    def parameters(self,p,obs):
        p,free,lo,hi = super().parameters(p,obs)
        x = np.array(PUBLISHED[self.retrieval][1:5])
        if self.mode=="fixed":
            p[3:7] = x
            free = free[(free<3)|(free>6)]
        else:
            release = {"box":[],"H2O":[0],"CO2":[1],"CO":[2],"CH4":[3],"pair":[1,2]}
            r = self.ratio()
            if r is not None:
                free = free[free!=5]
                lo[4] = max(lo[4],lo[5]-r)
                hi[4] = min(hi[4],hi[5]-r)
                p[5] = lo[5]
            keep = np.setdiff1d(np.arange(4),release[self.mode if r is None else "pair"])
            if self.methane:
                keep = keep[:0]
            left,right = ERROR[self.retrieval]
            lo[3+keep],hi[3+keep] = (x-left)[keep],(x+right)[keep]
        return p,free,lo,hi


def run(views,modes="fixed,box",multi="0",retrievals="ATMO,NEMESIS",weak=""):
    result = Results()
    t = 510 if weak else 480
    engine = Sulfur()
    tables = engine.load(t)
    case,profile = hypothesis(engine,"CS2+loss285+limited",3400)
    for v in views.split(","):
        obs = observation(v)
        key = v+"CS2+loss285+limited"
        if weak:
            assert v=="noiseThree-full" and weak in ("ppb30","off")
            p = best("uWeakRetry",v+weak).p
        else:
            p = best("uCrossLaw" if v=="noiseMix-full" else "uEdgeView",key).p
        for name in retrievals.split(","):
            for mode in modes.split(","):
                if mode=="corner" and name!="NEMESIS":
                    continue
                label = v+weak+name+mode+"_"+str(t)
                model = Constraint(**(vars(case)|dict(methane=p[6] if weak else 0.)),
                                   retrieval=name,mode=mode)
                other = p.copy()
                other[3:10] = PUBLISHED[name][1:]
                other[15:20],other[22] = 0.,-7.
                state,spread = fit_case(label,engine,tables,t,obs,model,
                                         [p,other] if int(multi) else [p],profile)
                _,free,lo,hi = model.parameters(p,obs)
                assert (state.p[free]>=lo[free]-1.e-8).all() and (state.p[free]<=hi[free]+1.e-8).all()
                if mode=="fixed":
                    np.testing.assert_allclose(state.p[3:7],PUBLISHED[name][1:5])
                if model.ratio() is not None:
                    state.p[5] = state.p[4]+model.ratio()
                    assert lo[5]<=state.p[5]<=hi[5] and np.sum(10.**state.p[3:10])<.75
                    plain = case.forward(engine,tables,t,profile)
                    np.testing.assert_allclose(plain(state.p),state.y,atol=1.e-6,rtol=0.)
                result.add(label,obs,state,spread)
    result.save(f"Carbon and oxygen gas constraints at {t} K. Marginal intervals do not specify a joint credible region.")


if __name__=="__main__":
    run(*sys.argv[1:])
