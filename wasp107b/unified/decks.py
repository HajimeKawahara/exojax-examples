"""Refit the same five-visit atmosphere with a prescribed opaque boundary."""
from copy import copy
import json
import sys

import jax.numpy as jnp
import numpy as np

from carbon import Sulfur
from errors import selected
from hidden import deck
from low_ch4 import model
from solve import Results, best, fit_case


def cloudy(engine,grains,cut,level):
    target = copy(engine)
    loading = (jnp.asarray(level*(engine.pressure>cut*1.e-6)),)
    def predict(p,f,tables,extra,dust):
        assert dust is None
        return engine.model(p,f,tables,extra,(grains,loading))
    target.model = predict
    return target


def run(views,labels,temps,source,multi="0"):
    engine = Sulfur()
    grains = deck(engine)
    output = Results()
    for t in map(int,temps.split(",")):
        tables = engine.load(t)
        for view in views.split(","):
            obs = selected(view[5:])
            for label in labels.split(","):
                tag,level = label.split("@")
                family,f = model(engine,tag)
                original = best(source,view+tag)
                cut = float(level)
                k = np.flatnonzero(engine.pressure>cut*1.e-6)[0]
                edge = float(engine.arts[0].pressure_boundary[k])*1.e6
                def forward(amount):
                    return family.forward(cloudy(engine,grains,cut,amount),tables,t,f)
                p = original.p.copy()
                if t==p[1]:
                    np.testing.assert_allclose(forward(0.)(p),original.y,atol=1.e-5,rtol=0.)
                other = p.copy()
                other[0] -= 1000.
                other[3:10] = [-2.,-3.5,-2.5,-5.8,-4.,-5.,-5.]
                other[15:20],other[22] = .01,-5.
                seeds = [p,other] if int(multi) else [p]
                name = f"{view}{label}_{t}"
                fit,spread = fit_case(name,cloudy(engine,grains,cut,.05),tables,t,obs,
                                      family,seeds,f)
                twice = forward(.10)(fit.p)
                output.add(name,obs,fit,spread)
                output.scores[name].update(boundary=edge,drift_ppm=np.max(abs(twice-fit.y)),
                    drift=np.linalg.norm(obs.residual(twice)-obs.residual(fit.y)))
                print(name,edge,output.scores[name]["drift_ppm"],flush=True)
        del tables
    output.out.with_name("scores.json").write_text(json.dumps(output.scores))
    output.save("Grey optical screen from the first layer deeper than the stated pressure. Includes the response to doubling the screen loading.")


if __name__=="__main__":
    run(*sys.argv[1:])
