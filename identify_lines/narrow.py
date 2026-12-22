"""Test fixed water predictions with FeH on narrow stellar spectra."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.special import voigt_profile

from catalog import partition
from exojax.database.core.broadening import doppler_sigma, gamma_exomol
from exojax.database.core.line_strength import line_strength_numpy
from exojax.database.hargreaves.api import MdbHargreaves
from stellar import C, GRID, VMR, compare, cross_sections, parameters, sky, sky_offset, spectra
from sunspot import atlas

E = Path("mceg/evidence")
LOWER = {1.500935:245876,1.62739:245878,1.6340953:198190,1.783361:198192,1.5310373:221670}
OTHER = {1.52085:(153353,181111),1.73535:(227941,198184),
         1.75665:(282830,263933),1.78675:(289313,258019)}


def variants(t,net,table):
    def update(*ids):
        return net.loc[list(ids),"delta"].to_dict()
    if t in OTHER:
        return {"proposal":update(*OTHER[t])}
    lo = LOWER[t]
    para = 209772 if lo==221670 else int(table.loc[table.lower==lo,"partner"].iloc[0])
    base = update(lo,para)
    def shifts(k):
        r = table[table.case==k].iloc[0]
        return base|{227978:r.do,215550:r.dp}
    out = {"proposal":shifts("blend"),"fixed_para":shifts("fixed_para"),
           "assigned":shifts("assigned")}
    if t==1.500935:
        j19 = update(307804,339360,326824,345419)
        out.update(j19=j19,both=j19|out["proposal"])
    return out


def iron(t,temp,p):
    center = 1.e4/t
    f = MdbHargreaves("data/FeH/Hargreaves2010",nurange=[4900.,6400.]).df
    f = f[abs(f.nu_lines-center)<25.]
    if not len(f):
        return None,None
    pf = partition("data/56Fe-1H__MoLLIST")
    nu = f.nu_lines.values
    s = line_strength_numpy(temp,f.Sij0.values,nu,f.elower.values,
                            np.interp(temp,*pf)/np.interp(296.,*pf))
    sigma = np.asarray(doppler_sigma(nu,temp,57.))
    width = float(gamma_exomol(p,temp,.5,.07))
    x = center*np.exp(-GRID/C)
    a = voigt_profile(x[:,None]-nu,sigma,width)*s*1.e18
    near = abs(nu-center)<center*8./C
    return a.sum(1),a[:,near].sum(1)


def observations():
    for name in ("dwarfs","moreDwarfs","otherDwarfs"):
        for r in pd.read_csv(E/(name+".csv")).itertuples():
            if r.water_contrast>4 and max(abs(r.odd-r.water),abs(r.even-r.water))<=2.:
                yield r,list(spectra(Path("data")/r.filename))
    # Average three adjacent FTS samples and retain the common mask.
    for row in pd.read_csv(E/"spot_cal.csv").query("band=='H'").itertuples():
        if abs(row.odd-row.even)>1.:
            continue
        nu,y,ok = atlas(row.spectrum)
        b = -(len(nu)%3) or None
        def mean(v):
            return v[:b].reshape(-1,3).mean(1)[::-1]
        x = C*np.log(1.e4/mean(nu))
        f = mean(np.where(ok,y,np.nan))
        star = SimpleNamespace(filename=f"J_spot{row.spectrum}",rv=-row.shift,resolution=300000.)
        yield star,[(0,x,f,np.ones_like(f),star.filename)]


def run(prefix,temp,pressure):
    params = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    net = pd.read_csv(E/"network.csv",index_col="level")
    table = pd.read_csv(E/"spin_prior.csv")
    stars = list(observations())
    sites = list(LOWER)+list(OTHER)
    centers = np.unique(np.r_[sites,pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    out = [],[],[]
    for t in sites:
        shifts = variants(t,net,table)
        ids = list(set().union(*shifts.values()))
        group = pd.DataFrame(dict(u=ids,l=ids))
        base,co,choices = cross_sections(t,group,temp,pressure,variants=shifts)
        feh,near = iron(t,temp,pressure)
        if feh is not None and near.max()>0:
            choices.update(no_local=(base,feh-near),double=(base,feh+near),
                           joint=(choices["proposal"],feh-near))
        earth = {}
        for star,data in stars:
            for piece in data:
                if not piece[1][0]-10 <= C*np.log(t)+star.rv <= piece[1][-1]+10:
                    continue
                if star.filename.startswith("J_spot"):
                    use = abs(piece[1]-C*np.log(t)-star.rv)<650.
                    piece = (piece[0],*(x[use] for x in piece[1:4]),piece[4])
                offset = sky_offset(star.filename,star.rv)
                if offset not in earth:
                    earth[offset] = sky(t,params,offset)
                compare(star,piece,t,(base,co,choices),earth[offset],centers,out,offset,feh)
        print(t,len(out[1]),flush=True)
    for key,d in zip(("fits","scores","samples"),[pd.DataFrame(out[0]),pd.DataFrame(out[1]),pd.concat(out[2])]):
        d.to_csv(prefix+"_"+key+".csv",index=False,float_format="%.9g")


if __name__=="__main__":
    run(sys.argv[1],float(sys.argv[2]),float(sys.argv[3]))
