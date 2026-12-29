"""Replay the fixed inventory comparisons with denser atmospheric grids."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from budget import Source
from carbon import Sulfur
from conserve import Budget
from detail import conditional
from errors import selected
from family import hypothesis
from full_pairs import distance, square
from model import SCALE
from passbands import U
from solve import activity, best, contamination


def run(grid,record,*cases):
    out = Path(os.environ["MCEG_RESULT"])
    primary = grid=="Grid"
    ip = "uIP" if primary else "uIP"+grid
    engine = Sulfur(jobs=tuple("u"+s+grid for s in ("Mid","Short","Long")),
                    ip=ip,grid="uCarbon" if primary else "uCarbon"+grid,dtype=np.float32)
    with np.load(U/ip/"stellar.npz") as f:
        color = f["ratios"][:,list(f["temp"]).index(3400)]-1.
    ix = activity(3400)[0]
    obs = selected("Mix-full")
    _,op = conditional()
    previous = json.loads((U/record/"pairs.json").read_text())["results"]["Mix"]
    states = {"free":best("uCrossLaw","noiseMix-fullCS2+loss285+limited")}
    mode = {"free":"gas"}
    for arg in cases:
        job,key,label,source = arg.split("/")
        states[key] = best(job,"noiseMix-full"+label)
        mode[key] = source
    source = {s:Source(s) for s in set(mode.values()) if s!="gas"}
    gas,f = hypothesis(engine,"CS2+loss285+limited",3400)
    y,summary,quiet = {},{},{}
    for t in sorted({s.p[1] for s in states.values()}):
        tables = engine.load(t)
        for key,s in states.items():
            if s.p[1]!=t:
                continue
            state = mode[key]
            case = gas if state=="gas" else Budget(star=3400,inventory=source[state])
            fn = case.forward(engine,tables,t,f)
            a = s.p[15:20][ix]
            mask = (1.-np.minimum(a,0.)*color)/(1.+np.maximum(a,0.)*color)
            quiet[key] = fn(s.p)/contamination(s.p,3400)
            y[key] = quiet[key]*mask
            del fn
            change = y[key]-s.y
            if primary:
                np.testing.assert_allclose(change,0.,atol=1.e-5)
            summary[key] = dict(maximum=abs(change).max(),
                norm=np.linalg.norm(obs.white(obs.observe(change))),
                delta_q=square(obs.residual(y[key]))-float(s.chi))
            print(key,t,summary[key],flush=True)
        del tables
    ref = states["free"]
    report = {}
    for key,s in states.items():
        if key=="free":
            continue
        q = previous["free_"+key]
        np.testing.assert_allclose(q["costs"],[ref.cost,s.cost],atol=1.e-7,rtol=0.)
        prior = square((ref.p[10:12]-s.p[10:12])/SCALE[10:12])
        paper = {}
        for case in ("fitted","quiet"):
            value = lambda k:y[k] if case=="fitted" else quiet[k]
            d = distance(value("free")-value(key),prior,"Mix",op)
            if primary:
                for tag,row in d["tests"].items():
                    np.testing.assert_allclose(row["distance"],q[case]["tests"][tag]["distance"],atol=1.e-5)
            paper[case] = d
        report[key] = paper
    np.savez(out.with_name("forecasts.npz"),**y)
    out.with_name("comparison.json").write_text(json.dumps(dict(shift=summary,pairs=report)))
    out.write_text(json.dumps(dict(summary="Atmospheric grid perturbation on fixed solutions with the same inventory and detector observations.")))


if __name__=="__main__":
    run(*sys.argv[1:])
