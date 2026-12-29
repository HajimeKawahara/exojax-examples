"""Use the existing two-sector forward model with one base radius and gravity."""
from dataclasses import dataclass
import sys
import numpy as np

from carbon import Sulfur
from family import hypothesis, observation, Family
from model import GASES
from retrieval import forward
from solve import STEP, Results, best, fit_case
from strata import CAP, INDEX


@dataclass(frozen=True)
class Two(Family):
    change: str = "thermal"

    def parameters(self,p,obs):
        step = p[21]
        p,free,lo,hi = super().parameters(p,obs)
        hi[INDEX] = np.minimum(hi[INDEX],CAP)
        if self.change!="thermal":
            # Independent hot-side log aerosol loading at coordinate 20.
            free = np.r_[free,20]
            lo[20],hi[20] = lo[2],hi[2]
            p[20],p[2] = p[2]+step,p[2]-step
            if self.change!="patch":
                i = 3+GASES.index('SO2' if self.change=='both' else self.change)
                free = np.r_[free,21]
                lo[21],hi[21] = lo[i],hi[i]
                p[21] = p[i]
                if self.change=='both':
                    free = np.r_[free,23]
                    p,lo,hi = [np.r_[v,v[4]] for v in (p,lo,hi)]
        return p,free,lo,hi

    def forward(self,engine,tables,t,profile=None):
        base = super().forward
        models = {temp:base(engine,grid,temp,profile) for temp,grid in tables.items()}
        def sector(p,temp):
            q = p.copy()
            q[1] = temp
            if temp==max(tables) and self.change!="thermal":
                q[2] = p[20]
                if self.change!="patch":
                    if self.change=='both':
                        q[7],q[4] = p[21],p[23]
                    else:
                        q[3+GASES.index(self.change)] = p[21]
            q[20:22] = [-30.,0.]
            return models[temp](q[:23])
        average = forward(sector,min(tables),max(tables),weight=.5)
        checked = False
        def prediction(p):
            nonlocal checked
            if not checked:
                q = p.copy()
                q[20] = p[2]
                if self.change not in ("thermal","patch"):
                    q[21] = p[7 if self.change=="both" else 3+GASES.index(self.change)]
                    if self.change=="both":
                        q[23] = p[4]
                y = average(q)
                expected = []
                for temp,model in models.items():
                    ref = p[:23].copy()
                    ref[1],ref[20],ref[21] = temp,-30.,0.
                    expected.append(model(ref))
                np.testing.assert_allclose(y,np.mean(expected,axis=0),atol=1.e-6,rtol=0.)
                checked = True
            return average(p)
        return prediction


def run(grid,labels,changes,view="poly",multi="0"):
    report = Results()
    engine = Sulfur()
    obs = observation(view)
    for pair in grid.split(","):
        low,high = map(int,pair.split("-"))
        assert high>low
        t = round((low+high)/2)
        tables = {a:engine.load(a) for a in (low,high)}
        for name in labels.split(","):
            if name in ("free","ppb30","off","bare30"):
                from low_ch4 import model
                omit_cs2 = name=="bare30"
                case,f = model(engine,"ppb30" if omit_cs2 else name,trace=not omit_cs2)
                key = "plain" if omit_cs2 else "CS2"
            else:
                case,f = hypothesis(engine,name,3400)
                key = name.removesuffix("+limited")
            if "+" not in key:
                key += "+loss285"
            p = best("uProfile","poly"+key).p.copy()
            assert not (case.grain or case.pair)
            for change in changes.split(","):
                two = Two(**vars(case),change=change)
                key = f"{view}{name}-{change}_{t}"
                a,b = p.copy(),p.copy()
                a[21],b[21] = -.6,.6
                sol,spread = fit_case(key,engine,tables,t,obs,two,[a,b] if int(multi) and change!="thermal" else [a],f,steps=np.r_[STEP,1.])
                report.add(key,obs,sol,spread)
        del tables
    report.save("Equal areas, common 1-bar radius and color. Hot and cold temperatures fixed by input pair. Temperature labels are rounded midpoints.")


if __name__=="__main__":
    run(*sys.argv[1:])
