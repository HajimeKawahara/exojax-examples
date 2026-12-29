"""Separate a single-state carbon oxide fit from two selective quench levels."""
from itertools import product
import json
import os
from pathlib import Path

import jax
import numpy as np

from quench import Cooling, Source, NAMES, U


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    old = json.loads((U/"uEquilibrium3/equilibrium.json").read_text())
    solar = dict(zip(old["elements"],old["solar"]))
    ratios = [.50,.55,solar["C"]/solar["O"]]
    src = Cooling("CH4")
    rows = []
    grid = product((35.,43.,51.),ratios,(.5,1.,1.5),(1500.,1550.,1600.),(1125.,1175.,1225.))
    for z,co,p,t1,t2 in [(10.**1.70,.51,10.**-.36,1019.,1019.),*grid]:
        point = (np.log10(z),co,t1,p)
        x,_ = Source.state(src,*point)
        y,_ = src.state(*point,(t2-700.)/(t1-700.))
        vmr = dict(zip(NAMES,y*1.e6))
        assert x[3]==y[3] and abs(sum(x)-sum(y))<1.e-10
        record = dict(z=z,co=co,p=p,t1=t1,t2=t2,vmr=vmr,initial=x[:3].tolist(),
                      ratio=x[2]/x[1],final=y[2]/y[1])
        # CH4 + 2 H2S -> CS2 + 4 H2. One extra gas molecule per event.
        for lower in (.72,.306):
            extent = max(0.,min(y[6]/2.,(y[3]-lower*1.e-6)/(1.+lower*1.e-6)))
            record["cap"+str(lower)] = (y[7]+extent)/(1.+extent)*1.e6
        rows.append(record)
    assert len(rows)==244
    out.with_name("source.json").write_text(json.dumps(dict(names=NAMES,rows=rows)))
    out.write_text(json.dumps(dict(summary="Illustrative ExoGibbs compositions at two quench levels from rounded figure markers. No chemical kinetics.")))


if __name__=="__main__":
    run()
