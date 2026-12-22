"""Refit the two atlas components outside the five candidate lines."""

from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from joint import marginalize,sky_modes
from model import Order,updates
from profiles import velocity
from r22_links import FAMILY,delta,states
from refit import changed
from telluric import VMR,column_templates,parameters


def sites():
    a = pd.read_csv(Path("mceg/evidence/r22_lines.csv"))
    a = a.query("block>=42 and n>=2 and err<.01 and step==1 and hot>1.e-24")
    return a.assign(target=np.where(a.u==426250,2.32248,1.e4/a.nu))


def fit(m,rows,params,bvc):
    z = states()
    levels = [*FAMILY,*rows.l]
    w = {k:z["w24"][k]-z["pok"][k] for k in levels}
    move = {k:v+(delta() if k in FAMILY else 0.) for k,v in w.items()}
    centers = np.r_[rows.target,pd.read_csv("anchors.csv").target]
    cover = dict(np.load(f"data/op_A{m}.npz"))["grid"]
    valid = rows[rows.nu.between(cover[0],cover[-1])]
    earth = {r.u:(*column_templates(r.target,params),bvc) for r in valid.itertuples()}
    for c in "AB":
        base = Order(c,m,centers)
        for field in (False,True):
            common = updates() if field else {}
            for k in levels:
                common.pop(k,None)
            null = changed(base,common)
            test = changed(base,common|move)
            net = changed(base,common|w)
            frozen = null.level_response(move)
            for r in valid.itertuples():
                v = velocity(base.wave,r.target,base.rv)
                mask = base.mask(r.target)
                if mask.sum()<8:
                    continue
                d = base.lines.query("u==@r.u and l==@r.l")
                assert len(d)==1
                old = null.absorption(d)
                change = null.absorption(d.assign(nu=r.proposed,el=d.el+w[r.l]))-old
                responses = dict(transfer=frozen,network=null.level_response(w),
                         single=null.response(change),omit=null.response(-old),
                         extra=null.response(change+old))
                trans,modes = sky_modes(base,r.target,*earth[r.u])
                for cut in (0.,.85,.95):
                    use = mask&(trans>=cut)
                    if use.sum()<8:
                        continue
                    transform = marginalize(base,use,modes)
                    core = use&(abs(v)<=6.)
                    def avg(x):
                        return x[core].mean() if core.any() else np.nan
                    def result(profile,baseline):
                        g = transform(profile)
                        return g@(2*transform(base.y-baseline)-g)
                    for name,baseline in (("published",base.ref),("direct",null.direct)):
                        if name=="published" and field:
                            continue
                        gains = {k:result(a,baseline) for k,a in responses.items()}
                        if name=="direct":
                            gains.update(refit=result(test.direct-null.direct,baseline),
                                         refit_network=result(net.direct-null.direct,baseline))
                        yield dict(component=c,order=m,field=field,baseline=name,cut=cut,
                         target=r.target,u=r.u,l=r.l,pixels=use.sum(),central=core.sum(),
                         obs=avg(base.y-baseline),center_change=avg(frozen),
                         norm=np.linalg.norm(transform(frozen)),**gains)


if __name__=="__main__":
    name,*orders = sys.argv[1:]
    params = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        bvc = np.loadtxt(archive.open("each_epoch_spectra/BVCs.txt"))
    # The default 60 evaluations can run out in order 82. Keep the same
    # objective and tolerances for the baseline and all refits.
    from scipy.optimize import least_squares
    from unittest.mock import patch
    def solve(*args,**kwargs):
        return least_squares(*args,**(kwargs|dict(max_nfev=240)))
    with patch("model.least_squares",solve):
        scores = [r for m in orders for r in fit(int(m),sites(),params,bvc)]
    pd.DataFrame(scores).to_csv(name+".csv",index=False,float_format="%.10g")
    print(len(scores))
