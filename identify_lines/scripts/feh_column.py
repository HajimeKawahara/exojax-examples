"""Refit the column on controls to test saturation in the 1.62739 um blend."""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from analog_column import Column, E, depth, iron, trace, variants, water_lines
from feh_scales import C, REFS, STEP, TARGET, kernel, orthramp, sample
from source_library import iron_groups


def column(catalog,temp=None,slope=None):
    if temp is None:
        o = Column(dict(np.load("data/op_A110.npz")))
    else:
        from opacity import background
        o = Column(background(110,"A",temp,slope))
    o.m,o.component = 110,"A"
    o.p = np.zeros(7)
    b = o.bg
    # Use the same line kernels for the perturbations and the complete column.
    o.lines = water_lines(o.grid,b["cutoff"],b["wings"])
    o.response = lambda dtau:dtau
    net = pd.read_csv(E/"network.csv",index_col="level")
    prior = pd.read_csv(E/"spin_prior.csv")
    pair = o.level_response(variants(TARGET,net,prior)["proposal"])
    single,local,strong = iron_groups()
    if temp is None:
        methane,ammonia = trace(o,catalog)["full"],trace(o,"NHfull")["full"]
    else:
        # Test warmer columns with methane from HITEMP and negligible ammonia.
        from blends import opacity
        assert catalog=="HITEMP"
        methane,ammonia = 1.e-6*opacity(o,"CH4"),0.
    gases = np.stack([5.e-4*b["h2o"],.001*iron(o),5.*methane,20.*depth(o,None)])
    fixed = b["cia"]+4.e-4*b["co"]+ammonia
    changes = dict(single10=(single,10),double_line=(single,2),omit_line=(single,0),
                   local10=(local,10),no_local=(local,0),no_strong=(strong,0))
    cuts = {q:.001*iron(o,group,scale)-gases[1] for q,(group,scale) in changes.items()}
    return o,fixed,gases,cuts,pair


def test(bank,name,x,y,good,spin,width,rows,samples):
    o,fixed,gases,cuts,pair = bank
    grid = C*np.log(1.e4/o.grid[::-1])
    use = good & (x>grid.min()+105)&(x<grid.max()-105)&(y>0)&np.isfinite(y)
    x,y = x[use],np.log(y[use])
    y -= np.median(y)
    train = (abs(x[:,None]-C*np.log(np.r_[REFS,TARGET,1.6340953]))>75.).all(1)
    assert train.sum()>250
    k = gaussian_filter1d(kernel(float(spin)),width/STEP/2.35482)
    base = np.polynomial.legendre.legvander(2*(x-x.mean())/np.ptp(x),4)
    def tau(p):
        return (fixed+np.einsum("i,ijk->jk",np.exp(p[:4]),gases)
                +o.bg["cloud"]/(10.*np.exp(p[4]))**2)
    def profile(p,dt):
        assert dt.min()>-1.e-7
        a = np.log(np.convolve(o.emit(np.maximum(0.,dt))[::-1],k,"same"))
        return np.interp(x-p[5],grid,a)*np.exp(p[6])
    # Marginalize smooth throughput by linear projection on control pixels.
    inv = np.linalg.pinv(base[train])
    def residual(p):
        a = y-profile(p,tau(p))
        return a-base@(inv@a[train])
    start = np.array([0.,0. if name in ("A","B") else np.log(10.),0.,0.,0.,0.,0.])
    prior = np.array([.65,2.,1.5,.55,.8,1.5,.4])
    def cost(p):
        return np.r_[residual(p)[train]/.025,(p-start)/prior]
    result = least_squares(cost,start,bounds=([-2.,-5.,-6.,-4.,-2.,-7.,-1.],
                                            [2.,6.,4.,1.,1.4,7.,1.]),
                           loss="soft_l1",ftol=2.e-6,max_nfev=80)
    assert result.success,result.message
    p = result.x
    water,feh,ch4,h2s,pc = np.exp(p[:5])*[500.,.001,5.,20.,10.]
    r = residual(p)
    scatter = r[train].std()
    dt = tau(p)
    before = profile(p,dt)
    tests = {q:a*np.exp(p[1]) for q,a in cuts.items()}
    tests.update(no_feh=-gases[1]*np.exp(p[1]),pair=pair*np.exp(p[0]),
                 no_ch4=-gases[2]*np.exp(p[2]),no_h2s=-gases[3]*np.exp(p[3]))
    diff = {q:profile(p,dt+a)-before for q,a in tests.items()}
    for t in np.r_[REFS,TARGET]:
        v = x-C*np.log(t)
        win = abs(v)<=40.
        if win.sum()<12:
            continue
        core = abs(v)<=6.
        d = diff if t==TARGET else {q:diff[q] for q in ["no_feh","no_strong"]}
        def pad(a):
            return np.pad(a[win],[(0,64-win.sum()),(0,0)][:a.ndim])/scatter
        U = np.column_stack([np.ones_like(v),v/40.])
        z = orthramp(pad(r),pad(U),pad(np.column_stack(list(d.values()))),np.ones(64))
        def mean(a):
            return a[core].mean() if core.any() else np.nan
        for i,(q,g) in enumerate(d.items()):
            rows.append(dict(name=name,target=t,proposal=q,water=water,feh=feh,ch4=ch4,
                             h2s=h2s,pc=pc,rv=p[5],contrast=np.exp(p[6]),scatter=scatter,
                             at_bound=abs(result.active_mask).sum(),controls=train.sum(),
                             n=win.sum(),core=mean(r),change=mean(g),norm=float(z["q"][i])**.5,
                             projected=float(2*z["score"][i]-z["q"][i])))
        if t==TARGET:
            samples.append(pd.DataFrame(dict(name=name,v=v[win],r=r[win],
                                             **{q:a[win] for q,a in d.items()})))
    print(name,feh,scatter,p[5],flush=True)


if __name__=="__main__":
    tag,catalog,*thermal = sys.argv[1:]
    bank = column(catalog,*map(float,thermal))
    rows,samples = [],[]
    for args in sample():
        test(bank,*args,rows,samples)
    pd.DataFrame(rows).to_csv(tag+"_scores.csv",index=False,float_format="%.10g")
    pd.concat(samples).to_csv(tag+"_profiles.csv",index=False,float_format="%.10g")
