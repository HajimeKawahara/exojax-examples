"""Check forecasts on denser grids."""
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import numpy as np

from carbon import Sulfur
from coincidence import tests, simulate, evaluate
from detector import sample
from detail import conditional
from errors import selected
from family import hypothesis
from full_pairs import distance, square
from model import SCALE
from molecular import band
from nearby import check, joint_check
from passbands import U, layout
from planet import manifest, read_op
from solve import activity, contamination


def forecasts(ext,temps,*cases):
    out = Path(os.environ["MCEG_RESULT"])
    ip = "uIP"+{"Grid":"","Deep":"","FineOther":"Fine","HotFine":"Fine","HighWarm":"High","Vertical":"Fine","Interior":"","PairFine":"Fine","PairHigh":"High","RimFine":"Fine"}.get(ext,ext)
    engine = Sulfur(jobs=tuple("u"+b+ext for b in ("Mid","Short","Long")),ip=ip,
                    grid="uCarbon"+("" if ext=="Grid" else ext))
    _,profile = hypothesis(engine,"CS2+loss285",3400)
    info = manifest(ip,"ip")
    index,_ = activity(3400)
    with np.load(U/ip/"stellar.npz") as f:
        c = f["ratios"][:,list(f["temp"]).index(3400)]-1.
    records,values = {},{}
    obs,op = conditional()
    ix = layout()[0]["G395H"][obs.mask]
    for t in map(int,temps.split(",")):
        pars,old,layers,curves = {},{},{},{}
        for case in cases:
            law,job,tags = case.split("/")
            rows = json.loads((U/job/"scores.json").read_text())
            with np.load(U/job/"fits.npz") as f:
                for tag in tags.split(","):
                    conserved = tag.startswith(("free-front","free-deep","free-mixed"))
                    cooled = tag.startswith("1-frontCS")
                    shaped = tag.startswith(("ATMO-","NEMESIS-","CO-"))
                    assert cooled or conserved or shaped or "loss285" in tag or tag.startswith(("off","ppb","front","CS2-"))
                    k = "noise"+law+"-full"+tag+"_"+str(t)
                    if k not in rows:
                        continue
                    key = job+"/"+k
                    p = np.array(rows[k]["p"])
                    assert len(p)==(28 if cooled else 23) and p[1]==t and p[12]==engine.slope
                    if shaped or tag.startswith("CS2-"):
                        from low_ch4 import dense_curve
                        curves[key] = dense_curve(engine,tag,p)
                    if cooled:
                        from quench import Cooling
                        info_src = json.loads((U/job/"sources.json").read_text())[k]
                        assert "p" not in tag and info_src["precursor"]=="CH4"
                        source = Cooling("CH4",t,info_src["sulfur"])
                        np.testing.assert_allclose(t+p[27]*(p[25]-t),info_src["second"])
                        layers[key] = source.profile(engine.pressure,p)
                    if conserved:
                        from budget import Source
                        inventory = Source(json.loads((U/job/"sources.json").read_text())[k]["precursor"])
                        inventory.cs_profile = tag.split("@")[0].partition("~")[2]
                        layers[key] = inventory.profile(engine.pressure,p)
                    pars[key],old[key] = p,f[k+"_y"]
                    values[key] = np.full(len(index),np.nan)
        lines,mass = engine.traces(t,["CS2"])
        for b,name in enumerate(("mid","short","long")):
            fn = band(engine,b,next(iter(pars.values())),lines,mass,profile)
            ops = read_op(info,name)
            for key,p in pars.items():
                y = fn(np.ones(8),p,layers.get(key),curves.get(key))
                for idx,start,w in ops:
                    values[key][np.asarray(idx)] = sample(start,w,y)
            print(t,name,len(pars),flush=True)
            del fn,ops
        del lines,mass
        for key,p in pars.items():
            law = key.split("/noise")[1].split("-full")[0]
            full = selected(law+"-full")
            f = p[15:20][index]
            color = (1.-np.minimum(f,0.)*c)/(1.+np.maximum(f,0.)*c)
            v = values[key]
            effect = np.max(abs(v*(color-contamination(p,3400))))
            v *= color
            if ext in ("Grid","Deep","Interior"):
                np.testing.assert_allclose(v,old[key],atol=1.e-5,rtol=0.)
            delta = v-old[key]
            assert np.isfinite(v).all()
            records[key] = dict(law=law,p=p.tolist(),peak=np.max(abs(full.observe(delta))),
                 star=effect,norm=np.linalg.norm(full.white(full.observe(delta))),
                 means=np.linalg.norm(op.bin_operator@delta[ix]),detail=np.linalg.norm(op.T@delta[ix]),
                 delta_q=square(full.residual(v))-square(full.residual(old[key])))
    assert values
    np.savez(out.with_name("forecasts.npz"),**values)
    out.with_name("errors.json").write_text(json.dumps(records))
    out.write_text(json.dumps(dict(summary="Fixed spectra on the selected grid.")))


def assess(source,lines):
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    joint_check.N = 30000
    records = json.loads((U/source/"errors.json").read_text())
    points = json.loads((U/lines/"tests.json").read_text())["tests"]
    values = dict(np.load(U/source/"forecasts.npz"))
    results,comparisons = {},{}
    for law in sorted({r["law"] for r in records.values()}):
        full = selected(law+"-full")
        f = tests(obs,law,"")
        sim = simulate(f,93492)
        labels = [k for k,r in records.items() if r["law"]==law]
        for k in labels:
            row = records[k]
            p = np.array(row["p"])
            fixed = check(full,k,values[k],p)
            pair = evaluate(f,obs,sim,values[k])
            line = points[source+"/"+k]
            results[k] = dict(fixed=fixed,paired=pair,line=line)
        for a,b in combinations(labels,2):
            p,q = [np.array(records[k]["p"]) for k in (a,b)]
            transfer = ("free-" in a or "free-" in b) and p[6]==q[6]
            change = p[6]!=q[6] and min(p[6],q[6])<-20.
            altitude = any(w in a+b for w in ("-step-","-power-","fullCO-","fullCS2-","~CS2-"))
            if p[1]!=q[1] or not (change or transfer or altitude or 28 in (len(p),len(q))):
                continue
            prior = square((p[10:12]-q[10:12])/SCALE[10:12])
            d = distance(values[a]-values[b],prior,law,op)
            comparisons[a+" "+b] = d
    out.with_name("checks.json").write_text(json.dumps(dict(points=results,pairs=comparisons)))
    out.write_text(json.dumps(dict(summary="Fixed tests and sampling power on one grid.")))


def increments(*grids):
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    ix = layout()[0]["G395H"][obs.mask]
    states = [json.loads((U/g/"errors.json").read_text()) for g in grids]
    data = [dict(np.load(U/g/"forecasts.npz")) for g in grids]
    keys = sorted(set.intersection(*(set(d) for d in data)))
    assert keys and all(set(d)==set(s) for d,s in zip(data,states))
    changes = {}
    for k in keys:
        law = states[0][k]["law"]
        v = selected(law+"-full")
        changes[k] = []
        for i in range(1,len(data)):
            a,b = states[i-1][k],states[i][k]
            assert a["law"]==b["law"]==law and a["p"]==b["p"]
            delta = data[i][k]-data[i-1][k]
            z = v.white(v.observe(delta))
            q = square(v.residual(data[i][k]))-square(v.residual(data[i-1][k]))
            assert abs(q-(b["delta_q"]-a["delta_q"]))<1.e-6
            changes[k].append(dict(norm=np.linalg.norm(z),peak=max(abs(v.observe(delta))),
                delta_q=q,means=np.linalg.norm(op.bin_operator@delta[ix]),
                detail=np.linalg.norm(op.T@delta[ix]),
                visits={name:square(z[r]) for name,r in v.rows.items()}))
    out.with_name("increments.json").write_text(json.dumps(dict(grids=grids,changes=changes)))
    out.write_text(json.dumps(dict(summary=f"Successive grids for {len(keys)} spectra.")))


if __name__=="__main__":
    {"fit":forecasts,"assess":assess,"steps":increments}[sys.argv[1]](*sys.argv[2:])
