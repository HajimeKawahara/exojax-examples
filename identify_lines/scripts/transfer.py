"""Test empirical stellar and foreground residuals on the T6 dwarf and CRIRES+."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from check_atlas import C,read_order
from frames import CHECKS,OVERLAP
from profiles import fwhm,velocity
from t6 import calibrate

E = Path("mceg/evidence")


def component(profile,c,v,extra=0.):
    d = profile[profile.component==c].sort_values("v")
    x = d.v.values
    y = d[["stellar","ground"]].values
    if extra>0 and np.all(np.diff(x)==2.):
        y = gaussian_filter1d(y,extra/2.,axis=0,mode="nearest")
    a = np.stack([np.interp(v,x,z,left=np.nan,right=np.nan) for z in y.T],axis=-1)
    for l,r in zip(x[:-1],x[1:]):
        if r-l>2:
            a[(v>l)&(v<r)] = np.nan
    return a


def compare(y,g,v):
    q,_ = np.linalg.qr(np.column_stack([np.ones_like(v),v]))
    r,a = y-q@(q.T@y),g-q@(q.T@g)
    h = r@a
    norm = np.linalg.norm(a,axis=0).clip(1.e-12)
    return h/norm,np.linalg.norm(r),norm


def external_eso(profiles):
    samples,fit = [pd.read_csv(E/("crplus_"+k+".csv")) for k in ("samples","fits")]
    keys = ["night","science","standard","chip","order"]
    frame = samples[samples.prediction=="endpoints"].merge(fit,on=keys,validate="many_to_one")
    for _,d in frame.groupby(keys+["target"]):
        z = d.iloc[0]
        s = profiles[(profiles.order==z.order)&(profiles.target==z.target)]
        if s.empty:
            continue
        m = int(z.order)
        gap = read_order("B",m)[-1]-read_order("A",m)[-1]+z.split
        u = d.v.values+(1-z.mix)*gap
        w = d.v.values-z.mix*gap
        pred = z.mix*component(s,"A",u)+(1-z.mix)*component(s,"B",w)
        for cut in (.65,.85):
            mask = (d.standard_flux.values>=cut)&np.isfinite(pred).all(axis=1)
            if mask.sum()<15:
                continue
            h,n,b = compare(d.eso.values[mask],pred[mask],d.v.values[mask])
            center = mask&(abs(d.v.values)<6)
            yield dict(**{k:int(z[k]) for k in keys},target=z.target,cut=cut,n=mask.sum(),
                       central=center.sum(),core=d.eso.values[center].mean() if center.any() else np.nan,
                       star=h[0]/n,ground=h[1]/n,scale=h[0]/b[0],gain=2*h[0]*b[0]-b[0]**2)


def transfer(data,fit,profile,t,m,teff,centers):
    good,ref,r,sigma,whiten,diag,_ = fit
    v = velocity(data[0],t,diag["rv"])
    s2 = (C/45000/2.35482)**2+diag["rotation"]**2/4
    g = []
    for c in "AB":
        extra = np.sqrt(max(0.,s2-(fwhm(t)/2.35482)**2-read_order(c,m)[5]**2/4))
        g.append(component(profile,c,v,extra))
    g = np.column_stack(g)
    use = good&(abs(v)<=45)&np.isfinite(g).all(axis=1)
    key = dict(order=m,target=t,teff=teff)
    if use.sum()<16:
        return dict(**key,n=use.sum()),None
    ctrl = good&(data[0]>data[0,0]+.001)&(data[0]<data[0,-1]-.001)
    for line in centers:
        ctrl &= abs(velocity(data[0],line,6.1))>100
    # Keep identical gaps for every translated test. Use the same correlation
    # model after dividing by local errors. The offsets overlap.
    idx = np.flatnonzero(use)
    shifts = np.arange(-idx[0],len(v)-idx[-1])
    shifted = shifts[:,None]+idx
    take = shifted[ctrl[shifted].all(axis=1)]
    tr = whiten(use)
    free = tr(np.column_stack([np.ones_like(v),v/50]))
    q,_ = np.linalg.qr(free)
    a = tr(g)
    a -= q@(q.T@a)
    norm = np.linalg.norm(a,axis=0).clip(1.e-12)
    h = tr(r)@a/norm
    control = np.zeros((len(v),len(take)))
    control[idx] = (r[take]/sigma[take]).T*sigma[idx,None]
    shifted_h = tr(control).T@a/norm if len(take) else np.empty((0,len(h)))
    center = use&(abs(v)<6)
    row = dict(**key,**diag,n=use.sum(),central=center.sum(),offsets=len(take),
               core=r[center].mean() if center.any() else np.nan)
    for j,k in enumerate(["A","sky_A","B","sky_B"]):
        row[k] = h[j]
        row["scale_"+k] = h[j]/norm[j]
        row["tail_"+k] = (1+(shifted_h[:,j]>=h[j]).sum())/(1+len(take))
    z = pd.DataFrame(dict(**key,v=v[use],r=r[use],ref=ref[use],sigma=sigma[use],
                         A=g[use,0],B=g[use,2],sky_A=g[use,1],sky_B=g[use,3]))
    return row,z


if __name__=="__main__":
    targets = pd.read_csv(E/"open.csv")
    pairs = list(zip(targets.order,targets.target))+OVERLAP+CHECKS
    profiles = pd.read_csv(E/"split_profiles.csv")
    profiles = profiles[~profiles.equal]
    centers = np.r_[pd.read_csv("table4.csv").rest_um,[t for m,t in pairs]]
    rows,samples = [],[]
    meta = json.loads(Path("data/tannock-dataverse.json").read_text())["data"]["latestVersion"]
    with ZipFile("data/tannock.zip") as z:
        for f in meta["files"]:
            d = f["dataFile"]
            assert hashlib.md5(z.read(d["filename"])).hexdigest()==d["md5"]
        bobcats = {t:np.loadtxt(z.open(f"Bobcat_Alternate_A_Model_teff{t}logg5.txt"))[::-1].T
                   for t in (1000,1100)}
        for m in sorted({k for k,t in pairs}):
            file, = [n for n in z.namelist() if n.endswith(f"order_{m:03}.txt")]
            data = np.loadtxt(z.open(file),delimiter=",",unpack=True)
            for teff,model in bobcats.items():
                fit = calibrate(data,model,centers)
                for k,t in pairs:
                    if k!=m:
                        continue
                    profile = profiles[(profiles.order==m)&(profiles.target==t)]
                    item,table = transfer(data,fit,profile,t,m,teff,centers)
                    rows.append(item)
                    if table is not None:
                        samples.append(table)
            print(m,len(rows),flush=True)
    pd.DataFrame(rows).to_csv("shape_t6.csv",index=False,float_format="%.9g")
    pd.concat(samples).to_csv("shape_profiles.csv",index=False,float_format="%.9g")
    pd.DataFrame(external_eso(profiles)).to_csv("shape_eso.csv",index=False,float_format="%.9g")
