"""Check companion-predicted water shifts in independent narrow spectra."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from narrow import E, iron, observations
from stellar import C, VMR, compare, cross_sections, parameters, sky, sky_offset, spectra
from opacity import BASE, xs
from stellar import GRID


def strengths(line,t,temp,p,shifts,choices):
    # The 4800.589 cm^-1 transition occurs in the nominal 4700-4800 file.
    # Select by both state IDs, independent of the tabulated block boundary.
    grid = 1.e4/t*np.exp(-GRID[::-1]/C)
    for label in ["unchanged","proposal"]:
        a = line.assign(nu=line.pok+shifts[label]-line.dl,el=line.el+line.dl)
        one = 1.e22*xs(grid,a,BASE,np.array([temp]),np.array([p]))[0,::-1]
        assert one.max()>0. and (choices[label]-one).min()>-1.e-9
        for name,weight in [("omit",-1.),("half",-.5),("strong",.5)]:
            choices[label+"_"+name] = choices[label]+weight*one


def run(name,temp,p,u,du):
    sites = pd.read_csv(E/"unlinked_lines.csv")
    sites = sites[(sites.u==u)&sites.preferred].rename(columns={"nu":"pok"}).copy()
    sites["target"] = 1.e4/(sites.pok-sites.dl+.5*du)
    params = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    stars = list(observations())
    cal = pd.read_csv(E/"spot_cal.csv")
    for r in pd.read_csv(E/"kDwarfs.csv").itertuples():
        if r.water_contrast>4 and max(abs(r.odd-r.water),abs(r.even-r.water))<=2.:
            stars.append((r,list(spectra(Path("data")/r.filename))))
    centers = np.unique(np.r_[sites.target,pd.read_csv("table4.csv").rest_um,
                              pd.read_csv("anchors.csv").target])
    out = [],[],[]
    shifts = dict(proposal=du,unchanged=0.,reverse=-du,atlas=2.*du/3.,column=4.*du/3.)
    shifts.update({f"step{i}":i*.02 for i in range(-22,23)})
    for r in sites.itertuples():
        t = r.target
        variants = {key:{r.l:r.dl,u:v} for key,v in shifts.items()}
        old,co,choices = cross_sections(t,sites[sites.l==r.l],temp,p,variants=variants)
        strengths(sites[sites.l==r.l],t,temp,p,shifts,choices)
        feh,_ = iron(t,temp,p) if t<2. else (None,None)
        earth = {}
        for star,data in stars:
            spot = star.filename.startswith("J_spot")
            if spot:
                band = "K" if t>2. else "H"
                loc = cal[(cal.band==band)&(cal.spectrum==int(star.filename[-1]))].iloc[0]
                star.rv = -loc["shift"]
            for piece in data:
                if not piece[1][0]-10<=C*np.log(t)+star.rv<=piece[1][-1]+10:
                    continue
                if spot:
                    use = abs(piece[1]-C*np.log(t)-star.rv)<650.
                    piece = (piece[0],*(x[use] for x in piece[1:4]),piece[4])
                offset = sky_offset(star.filename,star.rv)
                if offset not in earth:
                    earth[offset] = sky(t,params,offset)
                compare(star,piece,t,(old,co,choices),earth[offset],centers,out,offset,feh)
        print(u,r.l,t,len(out[0]),len(out[1]),flush=True)
    for tag,d in zip(("fits","scores","samples"),(pd.DataFrame(out[0]),pd.DataFrame(out[1]),pd.concat(out[2]))):
        d = d.merge(sites[["target","u","l"]],on="target",validate="many_to_one")
        if tag=="scores":
            d["delta"] = d.variant.str.split("_").str[0].map(shifts)
        d.to_csv(f"{name}_{tag}.csv",index=False,float_format="%.11g")


if __name__=="__main__":
    name,temp,p,u,du = sys.argv[1:]
    run(name,float(temp),float(p),int(u),float(du))
