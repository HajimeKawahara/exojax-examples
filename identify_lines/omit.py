"""Check whether the revised absorption is preferred to removing the line."""

import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from exojax.utils.information import orthramp_gaussian

from check_atlas import C
from joint import sky_modes
from model import Order
from profiles import velocity
from telluric import VMR, column_templates, parameters


def catalogue():
    frames = [pd.read_csv(f"mceg/evidence/{name}.csv") for name in ("transitions","neighbor_lines")]
    return pd.concat(frames).drop_duplicates(["order","target","u","l"])


def close_pairs(group):
    # A spin doublet unresolved at both positions is a single test.
    used = set()
    for row in group.itertuples():
        if row.u in used:
            continue
        same = group[(abs(group.nu/row.nu-1)*C<2.) & (abs(group.proposed/row.proposed-1)*C<2.)]
        assert not used.intersection(same.u)
        used.update(same.u)
        yield same


def score(y, g, free, gaussian):
    def pad(x):
        return np.pad(x, ((0,96-len(y)),(0,0)))
    r = orthramp_gaussian(pad(y[:,None])[:,0],pad(free),pad(g),np.ones(96),
                          gaussian_modes=pad(gaussian),nonnegative=True)
    q, projection = [np.asarray(r[k]) for k in ("q","score")]
    old,new = 2*projection-q
    best = np.asarray(r["delta_objective"])
    return dict(old=old,new=new,move=new-old,free=best[1]-best[0],
                old_scale=float(r["amplitude"][0]),new_scale=float(r["amplitude"][1]),
                old_norm=np.sqrt(q[0]),new_norm=np.sqrt(q[1]))


def compare(o, t, group, sky):
    shifts = dict(zip(group.u,group.du)) | dict(zip(group.l,group.dl))
    d = o.lines
    old = d[d.u.isin(shifts)|d.l.isin(shifts)]
    du,dl = [old[k].map(shifts).fillna(0.) for k in ("u","l")]
    new = old.assign(nu=old.nu+du-dl,el=old.el+dl)
    delta = o.absorption(new)-o.absorption(old)
    joint = o.response(delta)
    core = o.mask(t)
    transmission,nuisance = sky_modes(o,t,*sky)
    v = velocity(o.wave,t,o.rv)
    local = np.column_stack([o.ref,o.ref*v/50.,np.gradient(o.ref,v)])
    for pair in close_pairs(group):
        # All other transitions retain the same corrections in all three models.
        select = old.u.isin(pair.u)&old.l.isin(pair.l)
        assert select.sum()==len(pair)
        blank = delta-o.absorption(new[select])
        empty = o.response(blank)
        original = o.response(blank+o.absorption(old[select]))
        g = np.column_stack([original-empty,joint-empty])
        key = dict(component=o.component,order=o.m,target=t,upper=" ".join(map(str,pair.u)),
                   prediction=group.prediction.iloc[0])
        for name,mask,f in [("guard",core,local[:,:0]),("local",core,local),
                            ("clear",core&(transmission>=.85),local[:,:0])]:
            if mask.sum()<8:
                continue
            w = o.whiten(mask)
            for label,ref in [("atlas",o.ref),("direct",o.direct)]:
                yield dict(**key,mode=name,baseline=label,n=mask.sum(),
                           **score(w(o.y-ref-empty),w(g),w(f),w(nuisance)))


if __name__=="__main__":
    prefix,*orders = sys.argv[1:]
    d = catalogue()
    params = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as z:
        bvc = np.loadtxt(z.open("each_epoch_spectra/BVCs.txt"))
    rows = []
    for m in map(int,orders):
        models = [Order(c,m,d.target.unique()) for c in "AB"]
        for t,group in d[d.order==m].groupby("target"):
            sky = (*column_templates(t,params),bvc)
            for model in models:
                rows.extend(compare(model,t,group,sky))
        print(m,len(rows),flush=True)
        pd.DataFrame(rows).to_csv(prefix+".csv",index=False,float_format="%.9g")
