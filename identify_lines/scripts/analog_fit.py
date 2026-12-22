"""Transfer frozen responses to other L dwarfs with individual broadening."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from analog_velocity import STEP,kernel,spectra
from rr_flat import correct,standard
from rr_lsf import fit as standard_fit
from rr_science import C,E,atmosphere,fit,test

EXTRA = {76:[2.352295],82:[2.18466],87:[2.0574958],100:[1.78081],
         110:[1.6264,1.6340953],118:[1.51877]}


def calibrations(s,r,m,sky,rv,mask):
    x = C*np.log(s[0])
    with np.errstate(divide="ignore",invalid="ignore"):
        y = s[8]/s[1]
        var = s[6]*(y/s[5])**2
    good = np.isfinite(y+var)&(var>0)&(y>.04)&(y<1.25)
    for t in mask:
        good &= abs(x-C*np.log(t)-rv+r.BVC)>115.
    row = standard_fit(sky,x,y,np.hypot(.008,np.sqrt(var.clip(0))),good,85,2010,C/45000.)
    R = row["R"] if row.get("ok") else 45000.
    yield "continuum",correct(s,"continuum",m,r.CIVIL,None),R,row
    if row.get("ok"):
        obs = SimpleNamespace(civil=r.CIVIL,standard_id=r.STANDARD)
        table = pd.DataFrame([dict(**row,**vars(obs),part="all",order=m)])
        yield "standard",standard(s,table,obs,m,sky,R,0),R,row


def run(name,bank,orders):
    widths = pd.read_csv(E/"analog_register.csv",index_col="name")
    sites = pd.read_csv(E/"identifications.csv")
    anchors = pd.read_csv("anchors.csv")
    sample = list(spectra())
    fits,scores,profiles = [],[],[]
    for m in orders:
        targets = np.unique(np.r_[sites.loc[sites.order==m,"target"],anchors.loc[anchors.order==m,"target"],
                                  EXTRA.get(m,[])])
        mask = np.unique(np.r_[targets,sites.rest_um,anchors.target])
        model = dict(np.load(f"data/{bank}_{m}.npz"))
        grid = model.pop("grid")
        np.testing.assert_allclose(np.diff(grid),STEP,atol=1.e-6)
        w = np.concatenate([s[m][0] for _,s in sample])
        sky = atmosphere(C*np.log(w.min())-10.,C*np.log(w.max())+10.)
        for r,s in sample:
            rv,spin = widths.loc[r.NAME,["rv","spin"]]
            k = kernel(float(spin))
            star = {j:np.convolve(g,k,"same") for j,g in model.items()}
            template = grid,star.pop("flux"),star
            proposals = [q for q in star if not q.startswith("blend_")]
            for tag,data,R,a0 in calibrations(s[m],r,m,sky,rv,mask):
                key = dict(name=r.NAME,order=m,method=tag)
                row = dict(**key,start=rv,spin=spin,R=R,a0=a0.get("ok",False),a0_mad=a0.get("mad"))
                if np.isfinite(data[3]).sum()<100:
                    fits.append(dict(**row,status="no flux"))
                    continue
                d = fit(data,r.BVC,rv,sky,template,mask,R)
                fits.append(dict(**row,status="fit",**d["info"]))
                for t in targets:
                    p,tests = test(d,key,t,proposals)
                    profiles.append(p)
                    scores.extend(tests)
        print(m,len(fits),len(scores),flush=True)
    for tag,d in (("fits",pd.DataFrame(fits)),("scores",pd.DataFrame(scores)),
                  ("profiles",pd.concat(profiles))):
        d.to_csv(f"{name}_{tag}.csv",index=False,float_format="%.9g")


if __name__=="__main__":
    run(sys.argv[1],sys.argv[2],list(map(int,sys.argv[3:])))
