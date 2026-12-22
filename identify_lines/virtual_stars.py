"""Locate shared water transitions in narrow comparison spectra."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from catalog import BASE,water
from narrow import E, iron, observations, variants
from opacity import xs
from stellar import GRID
from stellar import C, VMR, compare, cross_sections, parameters, sky, sky_offset, spectra


def grid(r,net,prior):
    shifts = {r.l:net.at[r.l,"delta"]}
    if r.u==307804:
        shifts.update(variants(1.500935,net,prior)["both"])
        shifts.pop(r.u)
    du = net.at[r.u,"delta"]
    offsets = dict(proposal=du,unchanged=0.,reverse=-du)
    offsets.update({f"step{i}":round(x,4) for i,x in enumerate(np.arange(-.4,.401,.02))})
    return {k:shifts|{r.u:d} for k,d in offsets.items()}


def omit(r,t,temp,p,shifts,choices):
    # Subtract only this transition from each shifted line list.
    lines = water(int(r.pok//100))
    a = lines[(lines.u==r.u)&(lines.l==r.l)]
    assert len(a)==1
    nu = 1.e4/t*np.exp(-GRID[::-1]/C)
    for label in ("unchanged","proposal"):
        du,dl = shifts[label][r.u],shifts[label][r.l]
        d = a.assign(nu=a.nu+du-dl,el=a.el+dl)
        one = 1.e22*xs(nu,d,BASE,np.array([temp]),np.array([p]))[0,::-1]
        rest = choices[label]-one
        assert rest.min()>-1.e-10 and one.max()>0
        # Other lines of this upper level move too. Keep their wings in each control.
        choices[label+"_omit"] = rest
        for tag,scale in [("half",.5),("strong",1.5)]:
            choices[label+"_"+tag] = rest+scale*one


def run(name,temp,p,omission):
    params = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    net = pd.read_csv(E/"network.csv",index_col="level")
    prior = pd.read_csv(E/"spin_prior.csv")
    stars = list(observations())
    cal = pd.read_csv(E/"spot_cal.csv")
    for r in pd.read_csv(E/"kDwarfs.csv").itertuples():
        if r.water_contrast>4 and max(abs(r.odd-r.water),abs(r.even-r.water))<=2.:
            stars.append((r,list(spectra(Path("data")/r.filename))))
    # Keep the coverage and strength cuts independent of the stellar residuals.
    sites = pd.read_csv(E/"virtual_lines.csv").query("s1500>2.e-24 and pok>4025")
    sites["target"] = 2.e4/(sites.pok+sites.w24)
    centers = np.unique(np.r_[sites.target,pd.read_csv("table4.csv").rest_um,
                              pd.read_csv("anchors.csv").target])
    out = [],[],[]
    for r in sites.itertuples():
        t = r.target
        shifts = grid(r,net,prior)
        if omission:
            shifts = {k:v for k,v in shifts.items() if not k.startswith("step")}
        ids = list(shifts["proposal"])
        old,co,choices = cross_sections(t,pd.DataFrame(dict(u=ids,l=ids)),temp,p,variants=shifts)
        if omission:
            omit(r,t,temp,p,shifts,choices)
        feh,_ = iron(t,temp,p) if t<2. else (None,None)
        earth = {}
        for star,data in stars:
            spot = star.filename.startswith("J_spot")
            if spot:
                band = "K" if t>2 else "H"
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
        print(r.u,r.l,len(out[0]),len(out[1]),flush=True)
    for tag,d in zip(("fits","scores","samples"),(pd.DataFrame(out[0]),pd.DataFrame(out[1]),pd.concat(out[2]))):
        d = d.merge(sites[["target","u","l"]],on="target",validate="many_to_one")
        if tag=="scores":
            steps = {(r.u,r.l,k):v[r.u] for r in sites.itertuples() for k,v in grid(r,net,prior).items()}
            d["delta"] = [steps.get((r.u,r.l,r.variant.split("_")[0]),np.nan) for r in d.itertuples()]
        d.to_csv(f"{name}_{tag}.csv",index=False,float_format="%.11g")


if __name__=="__main__":
    run(sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),"--omit" in sys.argv)
