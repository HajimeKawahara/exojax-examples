"""Find residuals repeated across L dwarfs at a shared rest velocity."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from analog_velocity import STEP,kernel
from check_atlas import C
from exojax.utils.information import orthramp_gaussian

E = Path("mceg/evidence")
DV = np.arange(-36.,36.01,1.5)
KEY = ["order","target"]
STARS = E/"analog_register.csv"


def measure(z,cut):
    row = z.iloc[0]
    v = z.v.to_numpy()
    good = (z.tr>=cut)&(abs(v)<62.)
    if good.sum()<20:
        return
    # Use a unit area line. Positive amplitude means excess observed flux.
    k = kernel(float(row.spin))
    sigma = np.hypot(2.,C/(2.35482*row.R))
    profile = gaussian_filter1d(k,sigma/STEP)/STEP
    x = STEP*(np.arange(len(k))-len(k)//2)
    response = np.interp(v[:,None]-DV,x,profile,left=0.,right=0.)
    tr = z.tr.to_numpy().clip(.1)
    y = z.base.to_numpy()/tr
    err = np.hypot(z.error.to_numpy(),max(.012,1.4826*row.mad))/(tr*row.contrast)
    # The profiles have already been divided by the fitted transmission
    # and contrast. Allow local velocity, contrast and blend variations.
    modes = [.5*np.gradient(y,v),.15*(y-1),.10*(1-tr)]
    for key in ("no_ch4","no_nh3","no_h2s","no_feh","no_minor"):
        modes.append(.5*z[key].fillna(0.).to_numpy())
    def pad(a,constant=0.):
        return np.pad(np.asarray(a)[good],[(0,96-good.sum()),(0,0)][:np.ndim(a)],
                      constant_values=constant)
    jac = pad(np.column_stack([np.ones(len(v)),v/62.]))
    ctrl = pad(np.column_stack(modes))
    width = pad(err,1.)
    norm = np.sum(response**2,axis=0)
    covered = np.sum(response[good]**2,axis=0)>.7*norm
    covered &= norm>.7*(profile@profile)*STEP/np.median(np.diff(v))
    residual = z.residual.to_numpy()
    for label in ["base","water"]:
        if label=="water":
            residual = residual-z.w24.fillna(0.).to_numpy()
        o = orthramp_gaussian(pad(residual),jac,pad(response),width,gaussian_modes=ctrl)
        q,h = np.asarray(o["q"]),np.asarray(o["score"])
        valid = covered&(q>.01)
        yield label,np.where(valid,h,0.),np.where(valid,q,0.)


def curves():
    keys = ["order","method","name"]
    fits = pd.concat([pd.read_csv(p) for p in E.glob("seq*_fits.csv")])
    profiles = pd.concat([pd.read_csv(p) for p in E.glob("seq*_profiles.csv")])
    cols = keys+["spin","R","contrast","mad"]
    # The profile named "spin" is a water response. Here spin means v sin i.
    d = profiles.drop(columns="spin").merge(fits[cols],on=keys,validate="m:1")
    assert len(d)==len(profiles)
    rows = []
    for (m,t,name,method),z in d.groupby(KEY+["name","method"]):
        assert np.all(np.diff(z.v)>0)
        for cut in [.65,.85]:
            for base,h,q in measure(z,cut):
                rows.append(dict(order=m,target=t,name=name,method=method,cut=cut,
                                 base=base,h=h,q=q))
    return pd.DataFrame(rows)


def evaluate(d,names):
    h = np.zeros((len(names),len(DV)))
    q = np.zeros_like(h)
    assert d.name.is_unique
    for row in d.itertuples():
        i = names.index(row.name)
        h[i],q[i] = row.h,row.q
    # Cap the influence of any single noisy or peculiar spectrum.
    score = np.divide(h,np.sqrt(q),out=np.zeros_like(h),where=q>0.).clip(-5.,5.)
    n = (q>0).sum(axis=0)
    def scan(idx,minimum):
        count = (q[idx]>0).sum(axis=0)
        a = np.where(count>=minimum,score[idx].sum(axis=0)/np.sqrt(count.clip(1)),0.)
        peak = abs(a).argmax()
        return a,peak
    full,j = scan(slice(None),10)
    if not np.any(full):
        return
    rec = dict(n=n[j],v=DV[j],signed=full[j],same=(score[:,j]*full[j]>0).sum(),
               area=np.median(h[q[:,j]>0,j]/q[q[:,j]>0,j]))
    for i in range(2):
        a,p = scan(slice(i,None,2),5)
        b,_ = scan(slice(1-i,None,2),5)
        rec.update({f"v{i}":DV[p] if a[p] else np.nan,
                    f"sign{i}":np.sign(a[p]),f"test{i}":b[p]*np.sign(a[p])})
    mat = score/np.sqrt(n.clip(1))
    mat[:,n<10] = 0.
    return rec,mat


def randomize(mat):
    """Flip whole stars jointly across all searched windows and velocities."""
    n = len(mat)
    assert n==19
    bank = mat.reshape(n,-1)
    peak = abs(mat.sum(axis=0)).max(axis=1)
    local,global_ = np.zeros(len(peak)),np.zeros(len(peak))
    # Absolute maxima are invariant under flipping all signs.
    total = 2**(n-1)
    for start in range(0,total,512):
        flips = 1.-2.*((np.arange(start,start+512)[:,None]>>np.arange(n))&1)
        stat = abs((flips@bank).reshape(512,-1,len(DV))).max(axis=2)
        local += (stat>=peak-1.e-9).sum(axis=0)
        global_ += (stat.max(axis=1)[:,None]>=peak-1.e-9).sum(axis=0)
    return local/total,global_/total


if __name__=="__main__":
    d = curves()
    names = pd.read_csv(STARS).sort_values(["spin","name"]).name.to_list()
    rows,primary,grid = [],[],[]
    for (m,t,method,cut,base),z in d.groupby(KEY+["method","cut","base"]):
        result = evaluate(z,names)
        if result is None:
            continue
        rec,mat = result
        rec.update(order=m,target=t,method=method,cut=cut,baseline=base)
        rows.append(rec)
        if (method,cut,base)==("continuum",.85,"base"):
            primary.append(rec)
            grid.append(mat)
    local,all_sites = randomize(np.stack(grid,axis=1))
    for row,p,q in zip(primary,local,all_sites,strict=True):
        row.update(p_window=p,p_search=q)
    out = pd.DataFrame(rows)
    out["nu"] = 1.e4/out.target*np.exp(-out.v/C)
    out.to_csv("shared_peaks.csv",index=False,float_format="%.10g")
    print(len(names),len(primary),len(rows),sum(all_sites<.05))
