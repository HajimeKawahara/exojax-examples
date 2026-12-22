"""Estimate individual widths from the BT2 grid without fitting the stars."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import voigt_profile

from catalog import BASE,states
from opacity import line_parameters

E = Path("mceg/evidence")


def lines():
    a = pd.concat([pd.read_csv(p) for p in sorted(Path("data").glob("bt2*.dat"))])
    a = a.sort_values("bt2_nu").rename(columns=dict(bt2_A="A",bt2_nu="nu"))
    q = states()
    u,l = q["labels"][a.u],q["labels"][a.l]
    a = a.assign(g=q["g"][a.u],el=q["pok"][a.l],ju=u[:,3],jl=l[:,3],ku=u[:,4],kl=l[:,4])
    a["key"] = [f"{jl}_{kl}_{ju}_{ku}" for jl,kl,ju,ku in zip(a.jl,a.kl,a.ju,a.ku)]
    sources = ["exact76","exact79","exact81","exact83","jThirteen79","jThirteen119","wing"]
    tests = pd.concat([pd.read_csv(E/(k+"_lines.csv")) for k in sources]+
                      [pd.read_csv(E/"branch_open.csv")])
    tests = tests[["u","l"]].drop_duplicates().assign(selected=True)
    a = a.merge(tests,how="left",validate="1:1")
    assert a.selected.count()==len(tests)
    a["selected"] = a.selected.eq(True)
    return a


def fit(x,y,p,t,i,j,nu,s,sigma,width,group):
    # Sum the ten fine-grid cells per reported bin. BT2 positions are fixed.
    fine = x[:,None]+np.arange(-4.5,5)*.001
    k = j[group[j]==group[i]]
    other = j[group[j]!=group[i]]
    power = s[k].sum()
    def profile(idx,factor):
        d = fine[:,:,None]-nu[idx]
        lorentz = p[:,None,None,None]*width[idx]*factor
        return (voigt_profile(d,sigma[idx],lorentz).mean(axis=2)@s[idx])/power
    primary = profile(k,1.)
    background = profile(other,1.)
    obs = y/power
    delta = x-nu[i]
    def estimate(mask,idx,slope=True,free=False):
        z = delta[mask]
        b = np.column_stack([np.ones(len(z)),z])[:,:1+int(slope)]
        projection = np.eye(len(z))-b@np.linalg.pinv(b)
        def remove(d):
            return d[idx][:,mask]@projection
        goal = remove(obs-background)
        def loss(a):
            v = remove(profile(k,a))
            scale = np.sum(goal*v)/np.sum(v*v) if free else 1.
            return np.sum((goal-scale*v)**2)
        trial = minimize_scalar(loss,bounds=(.2,2.),method="bounded")
        return trial.x,np.sqrt(trial.fun/np.sum(goal**2))
    mask = abs(delta)<.115
    ratio,rms = estimate(mask,[1,2])
    pure,blend = primary[0,mask],background[0,mask]
    d = obs[0,mask]-pure-blend
    doppler = np.linalg.norm(d-np.median(d))/np.linalg.norm(pure)
    contam = np.linalg.norm(blend)/np.linalg.norm(pure)
    a,_ = estimate(abs(delta)<.075,[1],slope=False)
    b,_ = estimate(mask,[1,2],free=True)
    c,_ = estimate(abs(delta)<.155,[3])
    trial = profile(k,ratio)
    def check(model):
        r = (obs-background-model)[3]
        b = np.column_stack([np.ones(len(x)),delta])
        return np.linalg.norm(r-b@np.linalg.lstsq(b,r,rcond=None)[0])/np.linalg.norm(primary[3])
    return dict(T=t,standard=width[i],estimate=ratio*width[i],factor=ratio,rms=rms,
                doppler=doppler,contam=contam,core=a,free=b,high=c,before=check(primary),
                after=check(trial),fraction=s[i]/power)


def blend_controls(d,inside,s):
    # Withhold Table 4 together with any line in a nearby BT2 bin.
    nu = d.nu.to_numpy()
    ok = inside.copy()
    for site in pd.read_csv("table4.csv").rest_um.unique():
        ok &= abs(299792.458*np.log(1.e4/nu/site))>130.
    actual = states()["pok"][d.u]-states()["pok"][d.l]
    target = np.zeros(len(d),bool)
    for site in (2.18466,2.07405,1.98139,1.94519,1.62739,1.51877):
        close = abs(299792.458*np.log(1.e4/actual/site))<45.
        target |= close&(s>5.e-24)
        ok &= ~close
    d["selected"] = target
    # Prefer strong, isolated control lines, independently of grid widths.
    cs = np.r_[0.,np.cumsum(s)]
    lo,hi = np.searchsorted(nu,[nu-.18,nu+.18])
    score = s/(cs[hi]-cs[lo]+1.e-22)
    pairs = pd.MultiIndex.from_frame(d[["jl","ju"]])
    cand = ok&pairs.isin(pairs[target])&(s>1.e-23)
    ranks = pd.Series(score[cand],index=d.index[cand])
    best = ranks.groupby([d.jl,d.ju]).nlargest(15)
    print("Targets and controls",target.sum(),len(best),flush=True)
    return target|d.index.isin(best.index.get_level_values(-1))


if __name__=="__main__":
    grid = dict(np.load("data/bt2_grid.npz"))
    temp,p = grid["T"],grid["P"]
    d = lines()
    nu,s,sigma,width = line_parameters(d,BASE,temp,np.ones_like(temp))
    keys = d.key.to_numpy()
    # Include matched rotational labels from other vibrational bands.
    inside = d.nu.between(grid["nu"][0]+.18,grid["nu"][-1]-.18)
    wanted = d.selected|(inside&d.key.isin(d.key[d.selected])&(s[1]>1.e-23))
    filename = "bt2_width.csv"
    if sys.argv[1:]==["blends"]:
        wanted = blend_controls(d,inside,s[1])
        filename = "bt2_blends.csv"
    rows = []
    for i,r in d[wanted].iterrows():
        z = grid["nu"]
        sl = slice(*np.searchsorted(z,[r.nu-.18,r.nu+.18]))
        assert 35<=sl.stop-sl.start<=37
        j = np.arange(*np.searchsorted(nu,[r.nu-.55,r.nu+.55]))
        for it,t in enumerate(temp):
            data = fit(z[sl],grid["xs"][it,:,sl],p,t,i,j,nu,s[it],sigma[it],width[it],keys)
            rows.append(dict(u=r.u,l=r.l,key=r.key,nu=r.nu,selected=r.selected,**data))
    out = pd.DataFrame(rows)
    out["clean"] = (out.doppler<.03)&(out.contam<.25)&(out.rms<.03)
    out["stable"] = (out[["core","free","high"]].sub(out.factor,axis=0).abs().max(axis=1)<.05)
    out.to_csv(filename,index=False,float_format="%.11g")
    print(out.query("T==1400 and selected")[["u","key","factor","core","free","high","clean","stable"]])
