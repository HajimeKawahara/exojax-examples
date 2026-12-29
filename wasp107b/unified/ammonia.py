"""Test the ammonia prediction of the two fitted source examples on spent visits."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from budget import Source
from carbon import Sulfur
from detector import sample
from detail import conditional
from diagnose import deleted_blocks
from errors import selected
from full_pairs import distance, square
from model import SCALE
from molecular import band, NAMES
from passbands import U
from planet import manifest, read_op
from quench import Cooling
from solve import activity, best

CASES = ["uSourceEighth/noiseThree-full1-frontCS@0.98_510",
         "uWeakInventory/noiseThree-fullfree-frontCS@30_510"]


def read(job, name):
    return json.loads((U/job/(name+".json")).read_text())


def predictions(ext):
    src = "uSource"+ext
    grid = "" if ext == "Grid" else ext
    ip = "uIP"+grid
    model = Sulfur(jobs=tuple("u"+k+ext for k in ("Mid","Short","Long")),
                   ip=ip, grid="uCarbon"+grid)
    state = read(src,"errors")
    p,q = [np.asarray(state[k]["p"]) for k in CASES]
    assert p[1] == q[1] == 510.
    a = Cooling("CH4",510,.125).profile(model.pressure,p)
    b = Source("CO").profile(model.pressure,q)
    lines,mass = model.traces(510,["CS2"])
    info = manifest(ip,"ip")
    index,_ = activity(3400)
    with np.load(U/ip/"stellar.npz") as f:
        c = f["ratios"][:,list(f["temp"]).index(3400)]-1.
    factors = np.ones((2,len(NAMES)))
    factors[1,NAMES.index("NH3")] = 0.
    y = np.full((2,2,len(index)),np.nan)
    for i,name in enumerate(("mid","short","long")):
        fn = band(model,i,p,lines,mass)
        ops = read_op(info,name)
        for row,(pars,layers) in enumerate(((p,a),(q,b))):
            for j,switch in enumerate(factors):
                lam = fn(switch,pars,layers)
                for ix,start,w in ops:
                    y[row,j,np.asarray(ix)] = sample(start,w,lam)
        del fn,ops
    with np.load(U/src/"forecasts.npz") as f:
        for k,pars,fit in zip(CASES,(p,q),y,strict=True):
            u = pars[15:20][index]
            fit *= (1.-np.minimum(u,0.)*c)/(1.+np.maximum(u,0.)*c)
            np.testing.assert_allclose(fit[0],f[k],atol=1e-5,rtol=0)
    assert np.isfinite(y).all()
    return y,square((p[10:12]-q[10:12])/SCALE[10:12])


def scores(obs, first, second):
    records = {}
    for name,v in obs.obs.items():
        ix = obs.ix[name]
        x,y = v.observe(first[ix]),v.observe(second[ix])
        q = [square(v.white(v.data-u)) for u in (x,y)]
        row = dict(delta_q=q[0]-q[1],d2=square(v.white(x-y)))
        if name in ("G395H","F322W2","MIRI"):
            lo,hi = (10.,11.) if name == "MIRI" else (2.92,3.08)
            idx = np.flatnonzero((v.wave>=lo)&(v.wave<=hi))
            # Fixed means. Calibration and offsets are already marginalized.
            def predict(m):
                block, = deleted_blocks(v.data-m, np.zeros((len(m),0)), v.L, [idx])
                return block
            a,b = predict(x),predict(y)
            np.testing.assert_allclose(a.chi2-b.chi2,2*(b.logpdf-a.logpdf),atol=1e-7)
            d = b.error-a.error
            i = idx[np.argmax(abs((x-y)[idx]))]
            row.update(n=len(idx),peak_ppm=x[i]-y[i],peak_um=v.wave[i],
                       log_gain=a.logpdf-b.logpdf,conditional_d2=d@np.linalg.solve(a.covariance,d))
            assert 0 <= row["conditional_d2"] <= row["d2"]+1e-7
        records[name] = row
    return records


def transfer(a,b,views):
    from orthramp import factorize
    from paired import columns
    from passbands import layout, spec

    ix,wave = layout()
    cases = list(columns())+[("native",ix["G395H"],spec("native"))]
    table = {}
    for name,i,v in cases:
        w = wave[i]
        x = v.observe(np.column_stack((np.ones_like(w),w,w>3.77,w*(w>3.77))))
        idx = np.flatnonzero((v.wave>=2.92)&(v.wave<=3.08))
        d = np.column_stack([v.data-v.observe(y[i]) for y in (a,b)])
        row = {}
        for label,design in (("fixed",x[:,:0]),("flat",x)):
            op = factorize(design,cholesky=v.L)
            q = np.square(np.asarray(op.apply(d))).sum(0)
            t,u = [deleted_blocks(z,design,v.L,[idx])[0] for z in d.T]
            row[label] = dict(q=q[0]-q[1],local=t.chi2-u.chi2)
            np.testing.assert_allclose(row[label]["local"],2*(u.logpdf-t.logpdf),atol=1.e-6)
        table[name] = row
    for tag,key in (("native","Three"),("EEE","Three-means"),("full","Three-sing")):
        ref = views[key]["G395H"]
        r = table[tag]["fixed"]
        np.testing.assert_allclose([r["q"],r["local"]],
            [ref["delta_q"],-2.*ref["log_gain"]],atol=1.e-6,rtol=0.)
    return table


if __name__ == "__main__":
    out = Path(os.environ["MCEG_RESULT"])
    _,op = conditional()
    table = {}
    for arg in sys.argv[1:]:
        if arg in ("Grid","Fine","High"):
            p,scale = predictions(arg)
            (x,a),(y,b) = p
            pairs = dict(source=(x,y), disabled=(a,b), ammonia=(x,a), control=(y,b))
            old = read("uSource"+arg+"Check","checks")["pairs"][" ".join(CASES)]
        else:
            job,view = arg.split("/")
            first,second = [best(job,"noise"+view+"frontCS@30"+s) for s in ("@1245","")]
            x,y = first.y,second.y
            np.testing.assert_allclose(10.**first.p[8],1.245e-6,rtol=1e-10,atol=0.)
            assert second.p[8] == -30.
            pairs = dict(refit=(x,y))
            scale = square((first.p[10:12]-second.p[10:12])/SCALE[10:12])
        table[arg] = {}
        for label,(a,b) in pairs.items():
            prior = 0. if label in ("ammonia","control") else scale
            info = distance(a-b,prior,"Three",op)
            if label=="source":
                for k,test in info["tests"].items():
                    np.testing.assert_allclose(test["distance"],old["tests"][k]["distance"],atol=1e-6)
            info["views"] = {law:scores(selected(law),a,b) for law in
                             ("Three-full","Three","Three-means","Three-sing")}
            if label=="refit":
                cost = sum(q["delta_q"] for q in info["views"][view].values())
                np.testing.assert_allclose(cost,first.chi-second.chi,atol=1e-5)
            if label!="control" and arg not in ("Fine","Grid"):
                info["transfer"] = transfer(a,b,info["views"])
            table[arg][label] = info
            print(arg,label,round(info["tests"]["columns"]["distance"],5),flush=True)
    out.with_name("tests.json").write_text(json.dumps(table,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Conditional 3 and 10 micron ammonia scores for fixed fitted spectra. Same observations and covariance as the five-visit fit.")))
