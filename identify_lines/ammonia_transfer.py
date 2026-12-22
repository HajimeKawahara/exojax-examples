"""Use other lines in the NH3 R branch to predict the shape at 2.18466 µm."""

import sys

import numpy as np
import pandas as pd

from ammonia_family import SITE,UPPER
from catalog import C
from exojax.utils.information import orthramp
from model import Order
from profiles import modes,velocity
from trace_fit import install,trace
from trace_opacity import absorption


def family():
    d = pd.read_csv("mceg/evidence/ammonia_branch.csv")
    levels = pd.read_csv("mceg/evidence/coyute_levels.csv").set_index("id")
    return d.assign(g=levels.weight.loc[d.u].values,jl=d.lj,el=d.lcurrent,
                    old_el=levels.old.loc[d.l].values,nu=d.current)


def delta(o,d,ppm):
    old = d.assign(el=d.old_el,nu=d.old)
    a,b = [absorption(o,"NH3",z) for z in (old,d)]
    return 1.e-6*ppm*(a-b)


def evaluate(o,mask,g,controls):
    w = o.whiten(mask)
    y,j = w(o.y-o.ref),w(controls)
    z = np.asarray(orthramp(y,j,w(g[:,None]),np.ones(mask.sum()))["normal_responses"])[:,0]
    q,h = z@z,y@z
    stat = dict(pixels=len(y),q=q,score=h,fixed=2*h-q,opposite=-2*h-q,amp=h/q,z=h/np.sqrt(q))
    if mask.sum()<100:
        return stat
    offsets = np.arange(55,len(g)-55,3)
    shifted = g[(np.arange(len(g))[:,None]+offsets)%len(g)]
    # The comparison includes the original edge samples for each template.
    basis = np.linalg.qr(j,mode="reduced")[0]
    t = w(shifted)
    t -= basis@(basis.T@t)
    null = (y@t)/np.linalg.norm(t,axis=0).clip(1.e-10)
    stat.update(shifts=len(offsets),tail=(1.+np.sum(null>=stat["z"]))/(1+len(null)))
    v = C*np.log(o.wave[mask])
    which = ((v-v.min())//140).astype(int)
    hs,qs = np.bincount(which,weights=z*y),np.bincount(which,weights=z*z)
    stat.update(blocks=len(qs),jack_min=np.min((h-hs)/(q-qs)),jack_max=np.max((h-hs)/(q-qs)))
    return stat


def setup(c,m):
    x = pd.read_csv(f"mceg/evidence/trHITEMP{m}_fits.csv")
    fit = x[x.component==c].iloc[0]
    o = Order(c,m,[2.342557515])
    a,b = install(o,fit[[f"x{i}" for i in range(9)]].to_numpy(float),
                  [trace(o,"NH3")["full"],trace(o,"HITEMP")["full"]])
    return o,a,b,fit.nh3_ppm


def compare(c,m,d):
    o,a,b,ppm = setup(c,m)
    row = dict(component=c,order=m,ppm=ppm)
    target = d.family&d.u.isin(UPPER)
    use = d.family&~target
    if m<79:
        use = ~d.family
    # Hold the selected six lines at their current positions in the
    # off-target template. The data mask excludes all published targets.
    def new_minus_old(q):
        return -o.response(delta(o,d[q],ppm))
    branch = new_minus_old(use)
    g = new_minus_old(target) if m in (81,82) else np.zeros_like(branch)
    controls = np.column_stack([modes(C*np.log(o.wave),o.ref),o.response(a),o.response(b)])
    train = evaluate(o,o.keep,branch,controls)
    row.update(train)
    v = velocity(o.wave,SITE,o.rv)
    if m in (81,82):
        core = o.mask(SITE)
        local = np.column_stack([o.ref,o.ref*v/50,np.gradient(o.ref,v)])
        held = evaluate(o,core,g,local)
        scale = np.clip(train["amp"],0.,2.)
        row.update({"site_"+k:t for k,t in held.items()})
        row["transfer"] = 2*scale*held["score"]-scale**2*held["q"]
    profile = pd.DataFrame(dict(component=c,order=m,wave=o.wave/(1+o.rv/C),v=v,off=o.keep,
                         good=o.good,y=o.y,ref=o.ref,sigma=o.sigma,branch=branch,site=g))
    print(m,c,row["amp"],row["fixed"],row.get("transfer"),flush=True)
    return row,profile


if __name__=="__main__":
    prefix,*orders = sys.argv[1:]
    d = family()
    result = [compare(c,int(m),d) for m in orders for c in "AB"]
    rows,profiles = zip(*result)
    pd.DataFrame(rows).to_csv(prefix+"_scores.csv",index=False,float_format="%.9g")
    pd.concat(profiles).to_csv(prefix+"_profiles.csv",index=False,float_format="%.9g")
