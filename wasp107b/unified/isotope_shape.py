"""Retain the part of an isotope prediction orthogonal to competing CO shapes."""
import csv
import json
import os
from pathlib import Path

import numpy as np

from co_structure import clean, conditional, score, U
from pairs import power
from passbands import layout


def designs(obs,op,ix):
    w = clean(obs,op)[1]
    gas = op.T@(obs.cov@w[:8].T)
    c = op.T@(obs.cov@w[11:].T)
    g = np.c_[c,gas]
    shapes,co,width,both = [],[],[],[]
    with np.load(U/"uCOShapeDirectionsGrid/spectra.npz") as a, np.load(
            U/"uCOShapeControls/spectra.npz") as b:
        for k in b:
            if not k.startswith("uJointViews/noiseThree-means"):
                continue
            s = a[k][:,obs.mask]
            z = b[k][:,ix]
            np.testing.assert_allclose(z[0],s[0],rtol=0.,atol=1.e-5)
            shapes.append(z[0])
            co.append((s[2]-s[3])/.002)
            width.extend(z[[3,6]]-z[0])
            both.extend(z[[1,2]]-z[0])
    assert len(shapes)==6
    p = np.c_[g,op.T@(np.array(shapes[1:])-shapes[0]).T,op.T@np.array(co).T]
    m = np.c_[p,op.T@np.array(width).T]
    return dict(raw=None,cal=c,gases=g,profiles=p,width=m,
                shared=np.c_[m,op.T@np.array(both).T])


def run():
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    ix = layout()[0]["G395H"][obs.mask]
    trials = json.loads((U/"uCOShapeControlsScores/contrasts.json").read_text())["trials"]
    assert trials==[[i,j] for i in (1,.5,2) for j in (1,.5,2)]
    steps = designs(obs,op,ix)
    rows = []
    with (U/"uIsotopeWindowsReplay/agreement.csv").open() as f:
        for r in csv.DictReader(f):
            if (r["order"],r["window"])!=("first","4.87-4.95"):
                continue
            x = []
            for key in r["models"].split(","):
                job,name = key.split("/")
                with np.load(U/job/"fits.npz") as archive:
                    x.append(archive[name+"_y"][ix])
            delta = op.T@(x[1]-x[0])
            resid = op.T@(obs.data-.5*(x[1]+x[0]))
            last = float(r["detail"])
            for stage,h in steps.items():
                d,l = score(delta,resid,h)
                if stage=="raw":
                    np.testing.assert_allclose([d,2*l],[last,float(r["gain"])],atol=1.e-6,rtol=0.)
                assert 0.<d<=last+1.e-7
                last = d
                rows.append(dict(view=r["view"],change=r["change"],removed=stage,
                    distance2=d,retained=d/float(r["detail"]),log_ratio=l,
                    score=(l+.5*d)/np.sqrt(d),power=power(np.sqrt(d))))
    assert len(rows)==31*len(steps)
    with out.with_name("shapes.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out.write_text(json.dumps(dict(summary="Conditional isotope contrasts after cumulative removal of other patterns. Power uses only retained detail.")))


def widths(job):
    from itertools import product
    from fixed_windows import run as windows

    out = Path(os.environ["MCEG_RESULT"])
    windows(job,major=True,carbon=True)
    d = json.loads(out.with_name("windows.json").read_text())
    w = d["windows"]["4.87-4.95"]
    obs,op = conditional()
    ix = layout()[0]["G395H"][obs.mask]
    h = clean(obs,op)[1]
    design = op.T@(obs.cov@np.r_[h[:8],h[11:]].T)
    data = json.loads((U/job/"scores.json").read_text())
    base = json.loads((U/"uIsoGrid/scores.json").read_text())
    assert len(data)==45
    y = {}
    with np.load(U/job/"fits.npz") as f:
        for k,r in data.items():
            assert r["status"]>0 and r["optimality"]<20.
            if k.endswith("|Ref_510"):
                assert abs(r["cost"]-base[k.replace("|Ref","")]["cost"])<.01
            y[k] = f[k+"_y"][ix]
    views = "noiseMix-means noiseMix noiseMix-sing".split()
    changes = "CO@16 CO@0 both@2 both@16".split()
    sizes = "Ref Half Double".split()
    rows = []
    for v,tag,i,j in product(views,changes,sizes,sizes):
        a,b = v+"both@1|"+i+"_510",v+tag+"|"+j+"_510"
        m,n = [d["names"].index(job+"/"+s) for s in (a,b)]
        delta = op.T@(y[b]-y[a])
        resid = op.T@(obs.data-.5*(y[a]+y[b]))
        dist,l = score(delta,resid,None)
        p,c = score(delta,resid,design)
        gain = d["extra"][m]-d["extra"][n]
        np.testing.assert_allclose(2*l,gain,atol=1.e-6)
        assert p<=dist+1.e-7
        first,last = [w[o]["q"][m]-w[o]["q"][n] for o in ("first","last")]
        rows.append(dict(view=v,change=tag,reference=i,width=j,
            train0=data[a]["cost"],train1=data[b]["cost"],means=d["means"][m]-d["means"][n],
            extra=gain,first=first,last=last,distance2=dist,clean=p,clean_gain=2*c))
    with out.with_name("width.csv").open("w",newline="") as f:
        wr = csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    out.write_text(json.dumps(dict(summary="Three main CO widths per hypothesis at 510 K. Positive gains favor the changed isotope ratio in the conditional measurements.")))


if __name__=="__main__":
    import sys
    widths(*sys.argv[1:]) if sys.argv[1:] else run()
