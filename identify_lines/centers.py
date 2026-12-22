"""Recover line positions in the stellar spectra conditional on neighboring lines."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.ndimage import gaussian_filter1d
from scipy.special import voigt_profile
from astropy.io import fits
from exojax.utils.information import orthramp_gaussian

from check_atlas import C
from omit import catalogue, close_pairs
from opacity import BASE, line_parameters, water_lines
from stellar import GRID, STEP, cross_sections, registry, sky_offset
from telluric import V, VMR, parameters, tau

E = Path("mceg/evidence")
USE = abs(GRID)<=105
X = GRID[USE]
SCAN = np.arange(-50,51)*.01


def comparison(t, group, temp, pressure, background):
    original, co, updated = cross_sections(t,group,temp,pressure,background)
    nu = 1.e4/t*np.exp(-X/C)
    lines = water_lines(nu[::-1])
    pair = next(close_pairs(group))
    d = lines[lines.u.isin(pair.u)&lines.l.isin(pair.l)]
    assert len(d)==len(pair)
    corr = dict(zip(pair.u,pair.du))|dict(zip(pair.l,pair.dl))
    du,dl = [d[k].map(corr) for k in ("u","l")]
    moved = d.assign(nu=d.nu+du-dl,el=d.el+dl)
    def profile(table,extra):
        center,s,sigma,gamma = line_parameters(table,BASE,np.array([temp]),np.array([pressure]))
        delta = nu[None,None,:]-center[None,:,None]-extra[:,None,None]
        shape = voigt_profile(delta,sigma[0,:,None],np.asarray(gamma)[0,:,None])
        return 1.e22*(shape*s[0,:,None]).sum(axis=1)
    old = profile(d,np.zeros(1))
    new = profile(moved,np.r_[0.,SCAN])
    empty = (updated["proposal"][USE]-new[0]).clip(0.)
    return np.vstack([original[USE],empty,empty+old,empty+new]),co[USE]


def evaluate(t, row, sample, absorption, co, params):
    with_sky = not row.filename.startswith("J")
    resolution = fits.getval(Path("data")/row.filename,"SPEC_RES") if with_sky else 80400
    # The shape scan holds strengths and widths fixed at the proposed position.
    raw = (1+absorption*np.exp(row.h2o)+co*np.exp(row.co))**(-.35)
    raw = gaussian_filter1d(raw,row.blur/STEP,axis=1)
    if with_sky:
        offset = sky_offset(row.filename,row.rv)
        op = [tau(t*np.exp(offset/C),p) for p in params]
        sky = np.exp(-row.wet*op[0]-row.dry*np.sum(op[1:],axis=0))
        # Same grid interpolation as in stellar.py, restricted to the central tile.
        vel = X+row.rv_shift+row.rv-offset-row.sky
        raw *= np.interp(vel,X,np.interp(C*np.expm1(X/C),V,sky))
    raw = gaussian_filter1d(raw,C/resolution/2.35482/STEP,axis=1)
    y = sample[sample.core]
    profiles = np.stack([np.interp(y.v,X,r) for r in raw],axis=1)
    profiles *= (y.model.to_numpy()/profiles[:,0])[:,None]
    # Check against the original atmospheric calculation before using the scan.
    mismatch = abs(profiles[:,3]-profiles[:,0]-y.change).max()
    v = y.v.to_numpy()
    ref = profiles[:,1]
    r = y.flux.to_numpy()-ref
    g = profiles[:,2:]-ref[:,None]
    # Correlated shape diagnostic, never an absolute likelihood or error bar.
    corr = .8*np.exp(-.5*((v[:,None]-v)/3.)**2)+.2*np.eye(len(v))
    chol = np.linalg.cholesky(corr)*row.noise
    def design(a):
        return np.pad(solve_triangular(chol,a,lower=True),((0,96-len(v)),(0,0)))
    free = np.column_stack([ref,ref*v/40])
    modes = np.column_stack([.4*np.gradient(ref,v),.18*(ref-ref.mean()),
                             .15*ref*np.log(y.trans.to_numpy())])
    fit = orthramp_gaussian(design(r[:,None])[:,0],design(free),design(g),
                            np.ones(96),gaussian_modes=design(modes),nonnegative=True)
    q,score,amplitude,best = [np.asarray(fit[k]) for k in
                               ("q","score","amplitude","delta_objective")]
    fixed = 2*score-q
    usable = (q[2:]>.10) & (amplitude[2:]<3.)
    idx = np.argmax(np.where(usable,best[2:],-np.inf))
    identified = usable.any() and best[idx+2] > 0
    return dict(star=row.star,filename=row.filename,target=t,n=len(v),mismatch=mismatch,
                old=fixed[0],new=fixed[1],move=fixed[1]-fixed[0],free=best[1]-best[0],
                old_norm=np.sqrt(q[0]),new_norm=np.sqrt(q[1]),
                old_scale=amplitude[0],new_scale=amplitude[1],
                offset=SCAN[idx] if identified else np.nan,best=best[idx+2] if identified else 0.,
                gain_at_proposal=best[1])


def run(name, sources, temp, pressure, background):
    rows = []
    for source in sources:
        stats,samples = [pd.read_csv(E/f"{source}_{k}.csv") for k in ("fits","samples")]
        register = registry(source)
        velocities = pd.read_csv(E/(register+".csv"))
        stats = stats.merge(velocities[["filename","rv"]],on="filename",validate="many_to_one")
        rows.append((stats,samples))
    params = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    d = catalogue().drop_duplicates(["u","l"])
    outputs = []
    for t,group in d.groupby("target"):
        if not any(t in s.target.values for _,s in rows):
            continue
        bank = comparison(t,group,temp,pressure,background)
        for stats,samples in rows:
            for (path,chip),s in samples[samples.target==t].groupby(["filename","chip"]):
                row, = stats[(stats.filename==path)&(stats.chip==chip)&(stats.target==t)].itertuples()
                outputs.append(evaluate(t,row,s,*bank,params))
        print(t,len(outputs),outputs[-1]["mismatch"],flush=True)
    result = pd.DataFrame(outputs)
    print(result.mismatch.describe())
    result.to_csv(name+".csv",index=False,float_format="%.9g")


if __name__=="__main__":
    name,temp,p,*sources = sys.argv[1:]
    run(name,sources,float(temp),float(p),
        not any(s.endswith(("Raw","Original")) for s in sources))
