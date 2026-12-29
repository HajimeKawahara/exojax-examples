"""Re-evaluate the 520 K Sing comparison on two refined grids, without refitting."""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

from admission import read
from detail import conditional
from molecular import band, layout, manifest, read_op, sample, Sulfur, U
from solve import activity, SCALE, START
from strata import pattern
from sulfur_levels import sample as observations

UPPER = "CO-upper-4-30~"
DEEP = "CS2-deep-4-300"


def spectra(grid="Final"):
    reference = {"Final":"uFloorHigh","Return":"uFloorFine"}[grid]
    ip = "uIP"+grid
    engine = Sulfur(jobs=tuple("u"+b+grid for b in ("Mid","Short","Long")),
                    ip=ip,grid="uCarbon"+grid)
    states = {"uFloorSing/"+k:np.array(r["p"]) for k,r in read("uFloorSing","scores").items()}
    states.update({"uMiriInside/"+k:np.array(r["p"]) for k,r in read("uMiriInside","scores").items()
                   if "@" in k and k.endswith("_520")})
    assert len(states)==30 and all(p[1]==520 and p[12]==engine.slope for p in states.values())
    lines,mass = engine.traces(520,["CS2"])
    info = manifest(ip,"ip")
    index,_ = activity(3400)
    values = {k:np.full(len(index),np.nan) for k in states}
    curves = {s:pattern(engine.pressure,s+DEEP) for s in ("",UPPER)}
    for i,b in enumerate(("mid","short","long")):
        fn = band(engine,i,next(iter(states.values())),lines,mass)
        ops = read_op(info,b)
        for k,p in states.items():
            y = fn(np.ones(8),p,curve=curves[UPPER if UPPER in k else ""])
            for idx,start,w in ops:
                values[k][np.asarray(idx)] = sample(start,w,y)
        print(b,len(values),flush=True)
        del fn,ops
    with np.load(U/ip/"stellar.npz") as f:
        c = f["ratios"][:,list(f["temp"]).index(3400)]-1.
    with np.load(U/reference/"forecasts.npz") as ref:
        for k,p in states.items():
            h = p[15:20][index]
            values[k] *= (1.-np.minimum(h,0.)*c)/(1.+np.maximum(h,0.)*c)
            assert np.isfinite(values[k]).all()
            if k.startswith("uMiriInside/"):
                np.testing.assert_allclose(values[k],ref[k],atol=1.e-6,rtol=0.)
    return values


def compare(values):
    fits = read("uFloorSing","scores")
    obs,op = conditional()
    ix = layout()[0]["G395H"][obs.mask]
    views = {k:observations(k,False,rule="MIRIFlat") for k in ("full","native","means","sing")}
    with (U/"uFloorPlot/gain.csv").open() as f:
        baseline = list(csv.DictReader(f))
    assert len(baseline)==20
    with np.load(U/"uFloorSing/fits.npz") as original:
        for row in baseline:
            view = row["view"]
            sample_view = views[view]
            co = UPPER if row["co"]=="upper" else ""
            def costs(tag):
                name = f"noiseMIRIFlat-{view}{co}{DEEP}@{tag}_520"
                fit = fits[name]
                p = np.array(fit["p"])
                assert sum(10.**p[3:10])<.75
                prior = np.sum(((p[10:12]-START[10:12])/SCALE[10:12])**2)
                def score(y):
                    cost = sample_view.residual(y)
                    return cost@cost+prior
                np.testing.assert_allclose(score(original[name+"_y"]),fit["cost"],rtol=0.,atol=1.e-6)
                y = values["uFloorSing/"+name]
                r = obs.data-y[ix]
                q = [np.linalg.norm(m@r)**2 for m in (op.bin_operator,op.T)]
                np.testing.assert_allclose(sum(q),np.linalg.norm(obs.white(r))**2,rtol=0.,atol=1.e-6)
                return np.array([fit["cost"],score(y),*q])
            old,new,means,extra = costs("off")-costs(row["methane"])
            np.testing.assert_allclose(old,float(row["gain"]),atol=1.e-6,rtol=0.)
            yield dict(**row,final_gain=new,change=new-old,final_means=means,final_extra=extra,
                       final_rest=new-means-extra if view=="native" else None)


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    data = spectra(*sys.argv[1:])
    rows = list(compare(data))
    np.savez(out.with_name("forecasts.npz"),**data)
    with out.with_name("gain.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out.write_text(json.dumps(dict(summary="Fixed 520 K methane gain versus omission for all four samplings and both CO assumptions on the selected grid.")))
