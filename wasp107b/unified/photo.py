"""Illustrative pressure shapes motivated by Veillet et al. Fig. 3."""
from dataclasses import dataclass
from itertools import product
import sys

import numpy as np

from carbon import Sulfur
from family import observation
from solve import Results, best, fit_case
from strata import Layered, pattern


def shapes(pressure,shift):
    # Decade-scale assumptions, not kinetic calculations or a digitized curve.
    f = pattern(pressure,"base")
    x = np.log10(pressure)-shift
    def profile(logp,logf):
        return 10.**np.interp(x,logp,logf)
    f[3] = profile([-5.3,-5.,-4.5,-4.,-3.],[-8.,-4.,-1.,-.1,0.])
    f[4] = profile([-7.,-5.5,-4.,-2.,0.],[-1.3,0.,-1.9,-4.,-7.])
    f[6] = profile([-5.8,-5.,-4.5,-4.,-3.],[-7.,-4.5,-5.,-1.,0.])
    f[7] = profile([-5.5,-5.,-4.15,-3.,-1.,0.],[-6.,-.4,0.,-1.,-3.,-7.])
    return f


@dataclass(frozen=True)
class Challenge(Layered):
    case: str = "free"

    def parameters(self,p,obs):
        p,free,lo,hi = super().parameters(p,obs)
        if self.case=="off":
            free = free[free!=22]
            p[22] = -30.
        elif self.case=="weak":
            hi[22] = -7.
        elif self.case=="rich":
            p[6],p[22] = -3.5,-4.
            free = free[(free!=6)&(free!=22)]
        elif self.case=="ratio":
            hi[6] = min(hi[6],hi[22]+.5)
            free = free[free!=22]
            p[22] = -30.
        else:
            assert self.case=="free"
        return p,free,lo,hi

    def forward(self,engine,tables,t,profile):
        model = super().forward(engine,tables,t,profile)
        if self.case!="ratio":
            return model
        def tied(p):
            q = p.copy()
            q[22] = p[6]-.5
            return model(q)
        return tied


def run(views,cases,temps,shifts,multi="0"):
    report = Results()
    engine = Sulfur()
    a = best("uPressure","polyCS2+loss285").p.copy()
    a[7] = -6.
    b = a.copy()
    b[[6,7,9,22]] = [-4.5,-4.5,-4.,-4.]
    for t in map(int,temps.split(",")):
        tables = engine.load(t)
        for view,case,shift in product(views.split(","),cases.split(","),shifts.split(",")):
            obs = observation(view)
            hyp = Challenge(star=3400,trace="CS2",case=case,
                            constraint="limited" if view.startswith("noise") else "free")
            f = shapes(engine.pressure,float(shift))
            key = f"{view}{case}P{shift}_{t}"
            sol,spread = fit_case(key,engine,tables,t,obs,hyp,[a,b] if int(multi) else [a],f)
            report.add(key,obs,sol,spread)
        del tables
    report.save("Fitted pressure shapes. The ratio case uses log CS2 = log CH4 - 0.5 and ignores slot 22.")


if __name__=="__main__":
    run(*sys.argv[1:])
