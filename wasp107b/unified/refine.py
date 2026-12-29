"""Perturb only the numerical sampling of the same ExoJAX atmosphere."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from carbon import Sulfur
from detector import sample
from detail import conditional
from family import hypothesis, observation
from molecular import band
from passbands import U, layout, Sample
from planet import manifest, read_op
from solve import activity, best, contamination


def synthesis(engine,p,tag,ip):
    _,profile = hypothesis(engine,tag,3400)
    lines,mass = engine.traces(p[1],["CS2"])
    info = manifest(ip,"ip")
    y = np.full(len(layout()[1]),np.nan)
    for j,key in enumerate(("mid","short","long")):
        fn = band(engine,j,p,lines,mass,profile)
        depth = fn(np.ones(8))
        for ix,start,w in read_op(info,key):
            y[np.asarray(ix)] = sample(start,w,depth)
        del fn
    assert np.isfinite(y).all()
    ix,_ = activity(3400)
    with np.load(U/ip/"stellar.npz") as f:
        c = f["ratios"][:,list(f["temp"]).index(3400)]-1.
    frac = p[15:20][ix]
    color = (1.-np.minimum(frac,0.)*c)/(1.+np.maximum(frac,0.)*c)
    return y*color,np.max(abs(y*(color-contamination(p,3400))))


def run(ext,*items):
    dest = Path(os.environ["MCEG_RESULT"])
    standard = ext=="Grid"
    ip = "uIP" if ext in ("Grid","Level") else "uIP"+ext
    engine = Sulfur(jobs=tuple("u"+b+ext for b in ("Mid","Short","Long")),ip=ip,
                    grid="uCarbon" if standard else "uCarbon"+ext)
    full = Sample(mode="all",cut="full",level="none")
    g,operator = conditional()
    report,values = {},{}
    for item in items:
        job,view,tag = item.split("/")
        sol = best(job,view+tag)
        ref = observation(view)
        y,star = synthesis(engine,sol.p,tag,ip)
        delta = y-sol.y
        if standard:
            np.testing.assert_allclose(y,sol.y,rtol=0.,atol=1.e-5)
        score = sum(ref.costs(y).values())-sol.chi
        matched = np.linalg.norm(ref.white(ref.observe(delta)))
        combined = np.linalg.norm(full.white(full.observe(delta)))
        raw = g.observe(delta[layout()[0]["G395H"]])
        row = {}
        for k,v in full.obs.items():
            d = v.observe(delta[full.ix[k]])
            row[k] = dict(norm=np.linalg.norm(v.white(d)),peak=abs(d).max(),
                    wave=v.wave[abs(d).argmax()],rms=np.mean(d*d)**.5)
        report[item] = dict(temperature=sol.p[1],matched_norm=matched,full_norm=combined,
                  delta_q=float(score),color_ppm=star,extra_norm=np.linalg.norm(operator.T@raw),
                  means_norm=np.linalg.norm(operator.bin_operator@raw),visits=row)
        values[item] = y
        print(item,sol.p[1],round(matched,6),round(combined,6),round(float(score),6),flush=True)
        dest.with_name("errors.json").write_text(json.dumps(report))
    np.savez(dest.with_name("forecasts.npz"),**values)
    dest.write_text(json.dumps(dict(summary="Fixed physical state, exact standard transfer per band. Numerical changes to the full spectrum and conditional contrasts.")))


if __name__=="__main__":
    run(*sys.argv[1:])
