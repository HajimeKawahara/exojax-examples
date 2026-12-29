"""Cross the fitted water omission controls with response and stellar spectra."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

from detail import conditional, U
from hulls import support
from orthogonal import clean
from response_power import STARS, VARIANTS, read
from solve import contamination


def collect(out,*jobs):
    cases,skip = {},[]
    for job in jobs:
        with np.load(U/job/"fits.npz") as f:
            for key,v in read(job,"scores").items():
                tag,t = key.rsplit("_",1)
                if not tag.endswith(("CS2+loss285","CS2+loss285+noH2O",
                                     "frontCS@30","frontCS+noH2O@30")):
                    continue
                if tag.startswith("noise") and not tag.startswith("noiseThree"):
                    continue
                source = job+"/"+key
                if not v["status"] or v["optimality"]>=5.:
                    skip.append(source)
                    continue
                if key in cases and cases[key][0]["cost"]<=v["cost"]:
                    continue
                p = np.array(v["p"])
                assert (p[3]==-30.)==("noH2O" in tag)
                y = f[key+"_y"]/contamination(p,3400)
                cases[key] = (dict(source=source,tag=tag,t=int(t),cost=v["cost"]),p,y)
    rows,points,selected = zip(*cases.values())
    for row in rows:
        row["best"] = row["cost"]==min(a["cost"] for a in rows if a["tag"]==row["tag"])
    assert len(set(r["tag"] for r in rows))==14
    out.with_name("manifest.json").write_text(json.dumps(dict(selected=rows)))
    np.savez(out.with_name("planets.npz"),points=points,selected=selected)
    out.write_text(json.dumps(dict(summary="Water omission and control spectra at fitted temperatures. Skipped "+str(skip))))


def check(out,sample,source,*patterns):
    obs,op = conditional()
    names,w,c,_,_ = clean(obs,op)
    assert names[0]=="H2O"
    r = np.linalg.inv(c[:8,:8])[0]
    r /= np.sqrt(r[0])
    h = r@w[:8]
    v = h@obs.data
    sd = {k:float(np.sqrt(r@a["cov"]@r)) for k,a in read("uLineNoise","noise")["tests"].items()}
    np.testing.assert_allclose(sd["correlated"],1.,atol=1.e-8)
    nominal = {}
    for job in patterns:
        a = read(job,"windows")
        nominal.update(zip(a["names"],a["last"]["H2O"],strict=True))
    points = np.load(U/sample/"planets.npz")["points"]
    rows = read(sample,"manifest")["selected"]
    with np.load(U/source/"forecasts.npz") as f:
        for tag in VARIANTS:
            colors = f[tag][obs.mask]
            data = f[tag+"_selected"][:,obs.mask]
            for amount in (.05,.10):
                star = np.c_[np.ones(len(h)),1.+amount*(colors-1.)]
                for j,(y,row) in enumerate(zip(data,rows,strict=True)):
                    m = support(h*y,star,star)
                    row.setdefault(str(amount),{})[tag] = [v-m.upper,v-m.value]
                    if tag=="base":
                        f0 = points[j,15]
                        x = colors[:,STARS.index(3400)]-1.
                        fitted = v-h@(y*(1.-min(f0,0.)*x)/(1.+max(f0,0.)*x))
                        np.testing.assert_allclose(fitted,nominal[row["source"]],atol=1.e-6,rtol=0.)
                        if abs(f0)<=amount+1.e-7:
                            assert v-m.upper<=nominal[row["source"]]+1.e-6
                        row["nominal"] = nominal[row["source"]]
            print(tag,len(rows),flush=True)
    results = dict(names=names[:8],sd=sd,threshold=norm.isf(.01/8),rows=rows)
    out.with_name("ranges.json").write_text(json.dumps(results,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Water contrast after holding the other seven fixed line patterns out. Lower bounds and feasible minima, same spent spectra.")))


if __name__=="__main__":
    (collect if sys.argv[1]=="collect" else check)(Path(os.environ["MCEG_RESULT"]),*sys.argv[2:])
