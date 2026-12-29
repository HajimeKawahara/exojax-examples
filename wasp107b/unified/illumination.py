"""Compare quiet PHOENIX and constant illumination on G395H."""
import json
import os
from pathlib import Path

import numpy as np
from orthramp import factorize

from carbon import Sulfur
from detail import conditional
from detector import C, calibration, velocities
from instrument import DB, DISPERSION, sigma, star, table
from low_ch4 import model
from molecular import band
from orthogonal import clean
from passbands import arrays, layout, U
from repeat import view
from solve import contamination
from trial import digest

assert digest(U/"depot/methods/photon_weighted_response/photon_response.py")=="c70a2da75fa9583c65197adc603320126a32f122890861601b4591f860cb7eb3"
from methods.photon_weighted_response.photon_response import response


def pixels(nu,public=False,variant="base",order=None,count=9):
    files = [Path(DISPERSION),next(DB.glob("WAVE*.fits")),next(DB.glob("lte04400*.fits"))]
    assert json.loads((U/"uWeakShift/check.json").read_text())["inputs"]=={str(k):digest(k) for k in files}
    g,_,pub,_ = arrays()
    if public:
        w,d = pub["wave"],pub["width"]
        pix = w/(2.2*table(w))
    else:
        w,d = g["wave"],g["hi"]-g["lo"]
        pix = d
    offset,scale = calibration(g,w,variant)
    beta = C*sigma(w,pix,scale*w/table(w))/w
    z,q = np.polynomial.legendre.leggauss(order or (16 if public else 5))
    nodes = 1.e4/((w-pix*offset)[:,None]+d[:,None]*z/2.)
    v,y = velocities(count)
    v += {"red":10.,"blue":-10.}.get(variant,0.)
    wave = 1.e4/nu[None,:]*np.exp(v[:,None]/C)
    return (nu,nodes,q,beta),v,y,wave


def planets(engine,changes):
    for t in (510,480,545):
        group = [("uCOPressure",k) for k in ("ppb30","CO-upper-4-30@ppb30","CO-deep-4-30@ppb30")]
        if t==510:
            group += [("uDeckBasis",k) for k in ("off","NEMESIS","ATMO")]
        lines,mass = engine.traces(t,["CS2"])
        fn = None
        for job,tag in group:
            label = "noiseThree-full"+tag+"_"+str(t)
            p = np.array(json.loads((U/job/"scores.json").read_text())[label]["p"])
            with np.load(U/job/"fits.npz") as f:
                old = f[label+"_y"]
            if fn is None:
                fn = band(engine,0,p,lines,mass)
            family,curve = model(engine,tag)
            assert t==p[1] and (tag=="off" and p[6]<-20 or family.methane==p[6])
            def predict(delta):
                q = p.copy()
                q[5] += delta
                return fn(np.ones(8),q,curve=curve)
            yield label,p,old,np.column_stack([predict(d) for d in changes])
        del lines,mass,fn


def sample(nu,public):
    args,v,y,wave = pixels(nu,public)
    light = np.interp(wave,*star(4400))
    result = []
    for f in (light,np.ones_like(light)):
        op = response(*args,v,y,f)
        np.testing.assert_allclose(op.weights.sum(1),1.,atol=1.e-12,rtol=0.)
        result.append(op.matrix())
    return result


def run():
    out = Path(os.environ["MCEG_RESULT"])
    engine = Sulfur()
    nu = np.asarray(engine.arts[0].nu_grid)
    operators = {k:sample(nu,k=="Sing") for k in ("G395H","Sing")}
    obs,op = conditional()
    w = clean(obs,op)[1][:11]
    tests = {}
    for tag in ("native","means","sing"):
        _,v,x = view(tag,"Mix-full")
        tests[tag] = v,factorize(x,cholesky=v.L)
    shifts = np.arange(-30,31)*.02
    center = 30
    records = {}
    for label,p,old,bank in planets(engine,shifts):
        entry = {}
        for k,ops in operators.items():
            ix = layout()[0][k]
            exact,flat = [(a@bank)*contamination(p,3400)[ix,None] for a in ops]
            np.testing.assert_allclose(exact[:,center],old[ix],atol=1.e-5,rtol=0.)
            for tag in (("sing",) if k=="Sing" else ("native","means","detail")):
                if tag=="detail":
                    v = obs
                    _,_,x = view("native","Mix-full")
                    fit = factorize(op.T@x,noise_std=np.ones(op.rank))
                    data = op.T@v.data
                    a,b = [op.T@v.observe(s) for s in (exact,flat)]
                    white = lambda z:z
                else:
                    v,fit = tests[tag]
                    a,b = v.observe(exact),v.observe(flat)
                    white,data = v.white,v.data
                delta = b[:,center]-a[:,center]
                row = dict(norm=np.linalg.norm(white(delta)),peak=np.max(abs(delta)))
                if tag=="native":
                    row["lines"] = (w@delta).tolist()
                for key,f in (("fixed",white),("projected",fit.apply)):
                    r = np.asarray(f(a-a[:,[center]]))
                    s = np.asarray(f(b-a[:,[center]]))
                    assert np.argmin(np.linalg.norm(r,axis=0))==center
                    cost = np.sum(s*s,axis=0)
                    j = int(cost.argmin())
                    row[key] = dict(dex=shifts[j],boundary=j in (0,len(shifts)-1),
                                    d2=cost[j],curve=cost.tolist())
                row["delta_q"] = sum(white(data-b[:,center])**2)-sum(white(data-a[:,center])**2)
                entry[tag] = row
        for name in ("norm","delta_q"):
            z = [entry[tag][name] for tag in ("native","means","detail")]
            a,b,c = np.square(z) if name=="norm" else z
            np.testing.assert_allclose(a,b+c,atol=1.e-7)
        records[label] = entry
        print(label,[(k,r["fixed"]["dex"],r["projected"]["dex"]) for k,r in entry.items()],flush=True)
    out.with_name("bias.json").write_text(json.dumps(dict(shifts=shifts.tolist(),tests=records)))
    out.write_text(json.dumps(dict(summary="Noiseless CO fits ignoring stellar lines. Separate the means and extra detail and compare published sampling.")))


if __name__=="__main__":
    run()
