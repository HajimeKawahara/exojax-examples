"""Transfer line responses to CRIRES+ comparisons at their own spins and shifts."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from analog_velocity import STEP,kernel
from dwarfs import C,spectra
from exojax.utils.information import orthramp_gaussian
from rr_science import E,atmosphere,fit

SITES = {90:[1.98139],86:[2.07405],81:[2.18466],76:[2.34201,2.34465],
         78:[2.29338,2.29393]}


def stars(fast):
    table = pd.read_csv(E/"k_register.csv")
    mean = table[table.order==-1]
    if fast:
        for r in mean[mean.star.str.startswith("SIMP")].itertuples():
            # Gagne et al. (2017) and the independent template registration.
            yield r,"literature",11.5-r.bvc,50.9
            co = table[(table.filename==r.filename)&(table.order==75)]
            yield r,"control",co.rv.median(),co.spin.median()
    else:
        d = mean.merge(pd.read_csv(E/"kDwarfs.csv")[["filename","rv"]],
                       on="filename",suffixes=("","_line"))
        good = d.query("parts>=3 and corr>.4 and abs(rv-rv_line)<2")
        for r in good.itertuples():
            yield r,"control",r.rv,r.spin


def broaden(m,c,spin):
    if m in (90,86):
        name = f"kRaw{m}_{c}"
        tests = ["drop","balance","water_only","no_h2s"]
    elif m==81:
        name = "lK_81"
        tests = ["old_pair","old_others","no_nh3","no_ch4","mm"]
    else:
        name = f"btDisk_{c}"
        tests = ["mix","branch","lower","HITEMP","no_ch4"]
        # Only this comparison starts with an already rotating disk.
        spin = np.sqrt(spin**2-{"A":14.76,"B":24.79}[c]**2)
    d = dict(np.load(f"data/{name}.npz"))
    grid = d.pop("grid")
    np.testing.assert_allclose(np.diff(grid),STEP,atol=1.e-6)
    k = kernel(float(spin))
    values = {j:np.convolve(a,k,"same") for j,a in d.items()
              if j in tests or j=="flux" or j.startswith("blend_")}
    return (grid,values.pop("flux"),values),tests


def score(d,t,meta,tests):
    # Include the wings of fast rotators. The norm gives the expected
    # separation for an injected template at the reference amplitude.
    v = d["x"]-C*np.log(t)
    y,r = d["pred"],d["resid"]
    design = np.column_stack([y,y*v/85.,d["shift"]])
    g = np.column_stack([d["response"][k] for k in tests])
    for radius in (50.,85.):
        for cut in (.65,.85,.95):
            use = d["good"]&(abs(v)<=radius)&(d["tr"]>=cut)
            core = use&(abs(v)<=6.)
            if use.sum()<15:
                continue
            white = d["white"](use)
            def pad(a):
                return np.pad(white(a),[(0,256-use.sum()),(0,0)][:a.ndim])
            res = orthramp_gaussian(pad(r),pad(design),pad(g),np.ones(256),
                                    gaussian_modes=pad(d["control"]))
            for i,key in enumerate(tests):
                q,h = float(res["q"][i]),float(res["score"][i])
                a = g[use,i]/d["tr"][use]/d["contrast"]
                yield dict(**meta,radius=radius,cut=cut,n=use.sum(),core=core.sum(),
                           proposal=key,peak=max(abs(a)),norm=np.sqrt(q),gain=2*h-q,
                           score=h,unprojected=np.linalg.norm(white(g[:,i])))


def run(name,m,fast):
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    sample = list(stars(fast))
    data = {f:list(spectra(Path("data")/f)) for f in {r.filename for r,_,_,_ in sample}}
    sky = {}
    fits,scores = [],[]
    for r,reg,rv,spin in sample:
        for i,x,y,e,obj in data[r.filename]:
            targets = [t for t in SITES[m] if x[0]+55<C*np.log(t)+rv<x[-1]-55]
            if not targets:
                continue
            key = (i,round(x[0]/100))
            if key not in sky:
                sky[key] = atmosphere(x[0]-120.,x[-1]+120.)
            u,_ = sky[key]
            assert u[0]+30<x[0] and u[-1]-30>x[-1]
            spec = (np.exp(x/C),None,None,y,e**2)
            for c in ("L" if m==81 else "AB"):
                meta = dict(star=obj,filename=r.filename,chip=i,order=m,registration=reg,
                            atmosphere=c,start=rv,spin=spin,power=r.power)
                model,tests = broaden(m,c,spin)
                d = fit(spec,0.,rv,sky[key],model,centers,r.power,guard=145.)
                fits.append(dict(**meta,**d["info"]))
                for t in targets:
                    scores.extend(score(d,t,dict(**meta,target=t),tests))
        print(r.filename,reg,len(fits),len(scores),flush=True)
    assert scores
    for k,rows in (("fits",fits),("scores",scores)):
        pd.DataFrame(rows).to_csv(f"{name}_{k}.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    name,m,group = sys.argv[1:]
    run(name,int(m),group=="SIMP")
