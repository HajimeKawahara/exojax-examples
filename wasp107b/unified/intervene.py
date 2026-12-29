"""Check whether an observing statistic actually uses the target absorber."""
import json
import os
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np

from challenge import spectra
from marginal import Atmosphere, TEMPS
from passbands import U
from repeat import view
from robust import design


CASES = {"CH4":("uMethaneTime",6,[-6.14,-6.03,-30.]),
         "CS2":("uSulfurTime",22,[-6.,-7.,-30.])}


def read(job,key):
    return json.loads((U/job/(key+".json")).read_text())


def make(*gases):
    out = Path(os.environ["MCEG_RESULT"])
    engine = Atmosphere(limit=1)
    plans,rows,bank = {},{},{}
    for gas in gases:
        job,index,values = CASES[gas]
        group = read(job,"choices")
        names = group["A"]+group["B"]
        rows[gas] = np.array([read(j,"scores")[k]["p"] for j,k in map(lambda s:s.split("/"),names)])
        full = spectra(names).T
        assert set(rows[gas][:,1]).issubset(TEMPS)
        plans[gas] = dict(source=job,split=len(group["A"]),names=names,index=index,values=values)
        bank[gas] = np.full((2+len(values),*full.shape),np.nan)
        bank[gas][0] = full
    for t in TEMPS:
        if not any(t in v[:,1] for v in rows.values()):
            continue
        engine.load.cache_clear()
        tables,lines,mass = engine.load(t)
        for gas in gases:
            job,index,values = CASES[gas]
            for i in np.flatnonzero(rows[gas][:,1]==t):
                p = rows[gas][i].copy()
                np.testing.assert_allclose(engine(p),bank[gas][0,i],atol=1.e-5,rtol=0.)
                # Only remove absorption in the placebo. Keep the VMR for composition.
                xs,cs = tables,lines
                if gas=="CH4":
                    xs = tuple(b[:3]+(jnp.zeros_like(b[3]),)+b[4:] for b in tables)
                else:
                    cs = tuple((jnp.zeros_like(b[0]),) for b in lines)
                a = jnp.full((1,len(engine.profile[0])),10.**p[22])
                bank[gas][1,i] = engine.engine.model(p[:15],engine.profile,xs,(cs,a,mass))
                for k,v in enumerate(values,2):
                    p[index] = v
                    bank[gas][k,i] = engine(p)
                del xs,cs
        print("Checked backgrounds",t,flush=True)
        del tables,lines,mass
    assert all(np.isfinite(q).all() for q in bank.values())
    np.savez(out.with_name("planets.npz"),**bank)
    out.with_name("manifest.json").write_text(json.dumps(plans))
    out.write_text(json.dumps(dict(summary="ExoJAX opacity controls at fixed bulk and crossed abundances with restored bulk. Original predictions verified first.")))


def test(job,gas,choice,weights,items,steps="24"):
    dest = Path(os.environ["MCEG_RESULT"])
    a = read(job,"manifest")[gas]
    u = np.load(U/job/"planets.npz")[gas]
    split = a["split"]
    if gas=="CH4":
        targets = {"published":[-6.14,-6.03,-30.],"weak":[np.log10(3.e-8),-7.,-30.]}
        np.testing.assert_allclose(a["values"],targets[choice])
        left,right = np.vstack(u[2:4]),u[4]
    else:
        assert choice in ("cap","absent")
        left,right = u[2],u[3 if choice=="cap" else 4]
    bank = np.vstack((left,right)).T
    rng = np.random.default_rng(238401)
    data,stat = {},{}
    for name in weights.split(","):
        q = read(name,"plans")
        assert q["source"]==a["source"]
        with np.load(U/name/"weights.npz") as f:
            for label,h in f.items():
                ix,v,x = view(*label.split("/"))
                np.testing.assert_allclose(h@v.cov@h,1.,atol=1.e-6)
                np.testing.assert_allclose(h@x,0.,atol=1.e-6)
                def gaps(z):
                    g = h@v.observe(z[:,ix].T)
                    return g[:split].min()-g[split:].max()
                scores = [gaps(z) for z in u]
                assert scores[0]>=q["tests"][label]["lower"]-1.e-6
                cross = h@v.observe(bank[ix])
                stat[label] = dict(quiet=scores[0],suppressed=scores[1],
                                   common=scores[2:],crossed=cross[:len(left)].min()-cross[len(left):].max())
    new = {}
    for label in items.split(","):
        d,h = design(*label.split("/"),bank,len(left),int(steps),rng)
        data[label] = d
        if h is not None:
            new[label] = h
        print(label,d["steps"],round(d["lower"],5),round(d["upper"],5),flush=True)
    report = dict(source=job,gas=gas,choice=choice,original=stat,tests=data)
    dest.with_name("plans.json").write_text(json.dumps(report))
    np.savez(dest.with_name("weights.npz"),**new)
    dest.write_text(json.dumps(dict(summary="Suppression and composition controls for "+gas+
        ". These are counterfactuals, not fits or new observations.")))


if __name__=="__main__":
    if sys.argv[1]=="weak":
        CASES["CH4"] = ("uMethaneTime",6,[np.log10(3.e-8),-7.,-30.])
        make("CH4")
    else:
        (make if sys.argv[1]=="make" else test)(*sys.argv[2:])
