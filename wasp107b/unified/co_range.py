"""Vary the maximum CO mixing ratio in the three 30 microbar comparisons."""
from dataclasses import dataclass
import json
import sys

import numpy as np

from errors import selected
from passbands import U
from solve import Results, fit_case
from strata import Layered, Sulfur

SHAPE = {"weak":"base","upper":"CO-upper-4-30","deep":"CO-deep-4-30"}


@dataclass(frozen=True)
class Amount(Layered):
    fixed: float = -3.

    def parameters(self,p,obs):
        p,free,lo,hi = super().parameters(p,obs)
        p[5] = self.fixed
        assert lo[5]<self.fixed<hi[5] and 5 in free
        return p,free[free!=5],lo,hi


def run(temperatures,profiles,amounts):
    engine = Sulfur()
    obs = selected("Three-full")
    result = Results()
    original = json.loads((U/"uLevelProfiles/scores.json").read_text())
    locked = {}
    for t in map(int,temperatures.split(",")):
        tables = engine.load(t)
        for profile in profiles.split(","):
            name = "noiseThree-full"+SHAPE[profile]+"_"+str(t)
            anchor = original[name]
            p = np.array(anchor["p"])
            with np.load(U/"uLevelProfiles/fits.npz") as f:
                y = f[name+"_y"]
            for amount in ["ref",*amounts.split(",")]:
                co = p[5] if amount=="ref" else np.log10(float(amount))-6.
                hyp = Amount(star=3400,trace="CS2",label=SHAPE[profile],constraint="limited",
                             methane=np.log10(3.e-8),fixed=co)
                key = f"noiseThree-full{profile}{amount}_{t}"
                fn = hyp.forward(engine,tables,t)
                a = p.copy()
                a[5] = co
                locked[key] = fn(a)
                if amount=="ref":
                    np.testing.assert_allclose(locked[key],y,atol=1.e-5,rtol=0.)
                alt = a.copy()
                alt[3:5],alt[7:10] = [-2.,-3.5],[-4.,-5.,-5.]
                alt[15:20],alt[22] = .01,-4.2
                sol,spread = fit_case(key,engine,tables,t,obs,hyp,[a,alt])
                assert sol.status>0 and sol.optimality<20 and sol.p[5]==co
                if amount=="ref":
                    assert sol.cost<=anchor["cost"]+.005
                result.add(key,obs,sol,spread)
        del tables
    np.savez(result.out.with_name("locked.npz"),**locked)
    result.save("Fixed CO abundance in three profiles at .03 ppm methane. Refit all other parameters at fixed terminator temperature.")


if __name__=="__main__":
    run(*sys.argv[1:])
