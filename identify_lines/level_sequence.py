"""Measure the same upper-state shift on different bands of the L-dwarf sequence."""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from thermal_sequence import (C,E,SLOPE,STEP,Column,background,depth,iron,kernel,
                              model,opacity,spectra,test,water_lines)

# The line near 6538 cm-1 is in two orders.
SITES = {72:[(351571,320275)],86:[(351571,370405)],
         87:[(282830,313757),(289313,307738)],100:[(289313,258019)],
         102:[(282830,263933)],103:[(351571,320256)],
         117:[(351571,370395),(282830,313751)],118:[(282830,313751),(153353,181111)]}


def sample(m):
    stars = pd.read_csv(E/"analog_register.csv").set_index("name")
    fits = pd.read_csv(E/"thermal_fits.csv").groupby("name").common.first()
    widths = pd.concat(pd.read_csv(p) for p in sorted(E.glob("seq*_fits.csv")))
    widths = widths[widths.method=="continuum"].groupby("name").R.median()
    for r,orders in spectra():
        w,y,var,_,_,_,_,_,z = orders[m]
        with np.errstate(divide="ignore",invalid="ignore"):
            keep = (var>0)&(y>4*np.sqrt(var))&(z/y>.85)&(z/y<1.15)
        name = r.NAME
        x = C*np.log(w)+r.BVC-stars.at[name,"rv"]
        yield fits[name],(name,x,y,keep,stars.at[name,"spin"],C/widths[name],0)


def bank(m,temp):
    if m!=117:
        return model(m,temp)[:3]
    # The strong CoYuTe extract does not cover the blue limit of this order.
    bg = dict(np.load("data/op_A117.npz")) if temp==1300 else background(m,"A",temp,SLOPE[temp])
    o = Column(bg)
    o.p = np.zeros(7)
    gases = dict(h2o=5.e-4*bg["h2o"],ch4=5.e-6*opacity(o,"CH4"),
                 h2s=20.*depth(o,None),feh=.001*iron(o))
    return o,bg["cia"]+4.e-4*bg["co"],gases


def changes(o,u,l,du,dl):
    o.response = lambda dt:dt
    a = o.lines[(o.lines.u==u)&(o.lines.l==l)]
    assert len(a)==1
    nu = a.iloc[0].nu-dl
    same = o.level_response({u:0.,l:dl})
    old = o.absorption(a.assign(nu=nu,el=a.el+dl))
    edits = {k:("h2o",same+x*old) for k,x in [("unchanged",0.),("half",-.5),("strong",.5),("omit",-1.)]}
    moves = dict(proposal=du,reverse=-du)
    moves.update({f"grid{i}":k for i,k in enumerate(np.arange(-.4,.401,.04))})
    for k,x in moves.items():
        edits[k] = ("h2o",o.level_response({u:x,l:dl}))
    t = 1.e4/(nu+du)
    return pd.DataFrame([dict(target=t,v=0.,v0=0.,v1=0.)]),nu,edits,moves


def coverage(args,nu):
    name,x,_,keep,spin,width,_ = args
    v = x-C*np.log(1.e4/nu)
    k = gaussian_filter1d(kernel(float(spin)),np.hypot(width/2.35482,2.)/STEP)
    grid = (np.arange(len(k))-len(k)//2)*STEP
    return np.sum(np.interp(v[keep],grid,k,left=0.,right=0.)**2)*np.median(np.diff(v))/(k@k)/STEP


if __name__=="__main__":
    tag,m = sys.argv[1:]
    m = int(m)
    net = pd.read_csv(E/"network.csv").set_index("level").delta.to_dict()
    net[351571] = -.24
    stars = list(sample(m))
    assert len(stars)==19
    rows = []
    for temp in sorted({t for t,_ in stars}):
        o,fixed,gases = bank(m,temp)
        o.lines = water_lines(o.grid,o.bg["cutoff"],o.bg["wings"])
        centers = [1.e4/o.lines[(o.lines.u==u)&(o.lines.l==l)].nu.item() for u,l in SITES[m]]
        guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,
                                pd.read_csv("anchors.csv").target,centers])
        for u,l in SITES[m]:
            du = net[u]
            sites,nu,edits,moves = changes(o,u,l,du,net[l])
            for t,args in stars:
                if t!=temp:
                    continue
                before,after = (coverage(args,x) for x in [nu,nu+du])
                if min(before,after)<.3:
                    continue
                for r in test((o,fixed,gases,edits),m,temp,sites,guard,*args):
                    if r["proposal"] in ("peak","rest"):
                        continue
                    rows.append(dict(**r,u=u,l=l,old=nu,du=du,shift=moves.get(r["proposal"],0.),
                                     before=before,after=after))
    assert rows
    pd.DataFrame(rows).to_csv(tag+".csv",index=False,float_format="%.10g")
