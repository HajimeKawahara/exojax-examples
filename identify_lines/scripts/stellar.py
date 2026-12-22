"""Test water positions in narrow stellar lines with a local absorption model."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from catalog import BASE, CO, carbon_monoxide
from check_atlas import C
from dwarfs import spectra
from model import whitening
from opacity import water_lines, xs
from telluric import V, VMR, parameters, tau
from exojax.utils.information import orthramp_gaussian

STEP = .6
GRID = STEP*np.arange(-1100,1101)


def sky_offset(filename, rv):
    if filename.startswith(("K_","P_")):
        return 50.*round(rv/50.)
    return 24. if filename.startswith("M_") else 53.


def sky(t, params, offset):
    # Tile topocentric HITRAN optical depths. Fit dry and wet columns separately.
    layers = np.zeros((2,len(GRID)))
    for center in np.arange(-560,561,280):
        take = abs(GRID-center) <= 140.
        rest = t*np.exp((center+offset)/C)
        tau0 = [tau(rest,p) for p in params]
        for j, opacity in enumerate([tau0[0],np.sum(tau0[1:],axis=0)]):
            layers[j,take] = np.interp(C*np.expm1((GRID[take]-center)/C),V,opacity)
    return layers


def cross_sections(t, group, temp, pressure, background=True, variants=None):
    nu = 1e4/t*np.exp(-GRID[::-1]/C)
    def opacity(d, base=BASE):
        return 1.e22*xs(nu,d,base,np.array([temp]),np.array([pressure]))[0,::-1]
    d = water_lines(nu)
    co = carbon_monoxide()
    co = co[co.nu.between(nu[0]-10,nu[-1]+10) & (co.S>1.e-26)]
    affected = d.u.isin(group.u) | d.l.isin(group.u) | d.u.isin(group.l) | d.l.isin(group.l)
    old, other = d[affected], d[~affected]
    if background:
        # Update well-connected neighbors equally in all comparisons.
        accurate = (other.degree>=2) & (other.error<.01)
        other = other.assign(nu=other.nu+(other.du-other.dl).where(accurate,0.),
                             el=other.el+other.dl.where(accurate,0.))
    common = opacity(other)
    def change(shifts):
        du, dl = [old[k].map(shifts).fillna(0.) for k in ("u","l")]
        return common + opacity(old.assign(nu=old.nu+du-dl,el=old.el+dl))
    if variants is not None:
        return common+opacity(old),opacity(co,CO),{k:change(s) for k,s in variants.items()}
    shifts = dict(zip(group.u,group.du)) | dict(zip(group.l,group.dl))
    options = {"proposal":change(shifts)}
    if group.prediction.iloc[0] != "endpoints":
        net = pd.read_csv("mceg/evidence/network.csv",index_col="level")
        options["W2024"] = change(net.delta.loc[list(shifts)].to_dict())
    if len(group)>1:
        options["partners"] = change({k:v for k,v in shifts.items() if k != group.u.iloc[0]})
    return common+opacity(old),opacity(co,CO),options


def compare(star, piece, t, bank, earth, centers, out, offset, iron=None):
    chip,x,y,e,name = piece
    v = x-star.rv-C*np.log(t)
    use = (abs(v)<=600) & np.isfinite(y+e) & (y>0) & (e>0)
    if use.sum()<240 or (use & (abs(v)<=40)).sum()<25:
        return
    exo,co,options = bank
    keep = use.copy()
    for center in centers:
        keep &= abs(v-C*np.log(center/t))>75
    if keep.sum()<190:
        return
    flux = y/np.median(y[keep])
    telescope = not star.filename.startswith("J")
    res = (fits.getval(Path("data")/star.filename,"SPEC_RES") if telescope
           else getattr(star,"resolution",80400))
    # The fitted stellar parameters describe the line pattern, not abundances.
    def render(p,water=exo):
        rv, blur, h2o, carbon, norm, slope, curve, wet, dry, shift = p[:10]
        feh = iron
        if isinstance(water,tuple):
            water,feh = water
        tau = water*np.exp(h2o)+co*np.exp(carbon)
        if feh is not None:
            tau += feh*np.exp(p[10])
        raw = (1+tau)**(-.35)
        model = gaussian_filter1d(raw,blur/STEP)
        if telescope:
            transmission = np.exp(-wet*earth[0]-dry*earth[1])
            model *= np.interp(GRID+rv+star.rv-offset-shift,GRID,transmission)
        model = gaussian_filter1d(model,C/res/2.35482/STEP)
        z = v/600
        return np.interp(v-rv,GRID,model)*np.exp(norm+slope*z+curve*z*z)
    start = np.array([0.,1.5,0.,-1.,.1,0.,0.,1.,1.,0.])
    scale = np.array([.7,1.5,2.,2.,.4,.1,.1,.6,.2,.6])
    lo = [-3,.12,-6,-7,-1,-.5,-.5,.02,.3,-2]
    hi = [3,8,5,5,2,.5,.5,4,2,2]
    if iron is not None:
        start,scale = np.r_[start,0.],np.r_[scale,2.]
        lo.append(-8.)
        hi.append(5.)
    def loss(p):
        return np.r_[(flux-render(p))[keep]/.02,(p-start)/scale]
    fit = least_squares(loss,start,loss="soft_l1",bounds=(lo,hi),max_nfev=125)
    p = fit.x
    ref = render(p)
    residual = flux-ref
    trans = np.ones_like(ref)
    if telescope:
        no_sky = p.copy()
        no_sky[7:9] = 0.
        trans = ref/render(no_sky)
    noise = max(.008,1.4826*np.median(abs(residual[keep])))
    ctrl = keep & (trans>.9)
    if ctrl.sum()<120:
        return
    core = use & (trans>.90) & (abs(v)<=40)
    key = dict(star=name,filename=star.filename,chip=chip,target=t)
    info = dict(**key,success=fit.success,n=core.sum(),controls=ctrl.sum(),noise=noise,
                rv_shift=p[0],blur=p[1],h2o=p[2],co=p[3],wet=p[7],dry=p[8],sky=p[9])
    if iron is not None:
        info.update(log_feh=p[10],bounds=np.count_nonzero(fit.active_mask))
    out[0].append(info)
    if not fit.success or core.sum()<18 or np.ptp(v[core])<32:
        return
    whiten, _ = whitening(residual,np.full_like(v,noise),ctrl,lag=20)
    transform = whiten(core)
    size = 96*int(np.ceil(core.sum()/96))
    def design(a):
        return np.pad(transform(a),((0,size-core.sum()),(0,0)))
    fixed = np.column_stack([ref,ref*v/40])
    shifts = np.eye(len(p))*.01
    modes = np.column_stack([(render(p+shifts[i])-ref)*std/.01
                             for i,std in [(0,.4),(1,.4),(2,.2),(3,.2),(7,.15),(8,.05),(9,.15)]])
    if iron is not None:
        modes = np.column_stack([modes, (render(p+shifts[10])-ref)*.3/.01])
    take = use & (abs(v)<=46)
    for label, water in options.items():
        g = render(p,water)-ref
        result = orthramp_gaussian(design(residual[:,None])[:,0],design(fixed),
                                    design(g[:,None]),np.ones(size),gaussian_modes=design(modes))
        q = float(result["q"][0])
        gain = float(2*result["score"][0]-q)
        out[1].append(dict(**key,variant=label,n=core.sum(),gain=gain,norm=np.sqrt(q),
                           amplitude=float(result["amplitude"][0]),
                           reduction=np.std(residual[core])-np.std((residual-g)[core])))
        if label == "proposal":
            out[2].append(pd.DataFrame(dict(**key,v=v[take]-p[0],flux=flux[take],
                          model=ref[take],change=g[take],trans=trans[take],core=core[take])))


def registry(source):
    for group, table in (("stellarK","kDwarfs"),("stellarExtra","moreDwarfs"),
                         ("stellarOther","otherDwarfs")):
        if source.startswith(group):
            return table
    return "dwarfs"


def run(prefix, temp, pressure, background):
    sites = pd.concat([pd.read_csv("mceg/evidence/"+k+".csv")
                       for k in ("transitions","neighbor_lines")]).drop_duplicates(["u","l"])
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,sites.target])
    params = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    register = registry(prefix)
    stars = [(r,list(spectra(Path("data")/r.filename)))
             for r in pd.read_csv(f"mceg/evidence/{register}.csv").itertuples()
             if r.water_contrast>4 and max(abs(r.odd-r.water),abs(r.even-r.water))<=2.]
    out = [],[],[]
    interval = (1.99,2.46) if register == "kDwarfs" else (1.48,1.795)
    for t, group in sites[sites.target.between(*interval)].groupby("target"):
        matches = [(s,p) for s,data in stars for p in data
                   if p[1][0]-10 <= C*np.log(t)+s.rv <= p[1][-1]+10]
        if not matches:
            continue
        bank = cross_sections(t,group,temp,pressure,background)
        earth = {}
        for star,piece in matches:
            offset = sky_offset(star.filename,star.rv)
            if offset not in earth:
                earth[offset] = sky(t,params,offset)
            compare(star,piece,t,bank,earth[offset],centers,out,offset)
        print(t,len(out[1]),flush=True)
    for key,d in zip(("fits","scores","samples"),[pd.DataFrame(out[0]),
                     pd.DataFrame(out[1]),pd.concat(out[2])]):
        d.to_csv(prefix+"_"+key+".csv",index=False,float_format="%.9g")


if __name__=="__main__":
    run(sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),"raw" not in sys.argv)
