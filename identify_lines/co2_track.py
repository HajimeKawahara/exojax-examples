"""Test the velocity track of terrestrial CO2 P(38)e on held-out spectra."""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from foreground import MODES
from sky_split import derivatives, predict, sampled
from telluric import C, VMR, parameters, read_order

T, M, NU = 2.07405, 86, 4821.059866


def changes(x):
    # Keep the set of usable columns fixed under resampling of whole nights.
    d = x-np.nanmean(x,axis=0,keepdims=True)
    return d-np.nanmean(d,axis=1,keepdims=True)


def scores(x):
    d = changes(x)
    y = d[:,:,:1]
    return 1.-np.nansum((y-d[:,:,1:])**2,axis=(0,1))/np.nansum(y*y)


def sample(c,data,lines,oh,atm,groups):
    basis = derivatives(T,lines)
    mask = predict(T,M,c,data,basis,oh)[3]
    v,y,ref = sampled(T,M,c,data,basis,oh)
    def design(new,field=data):
        _,obs,a = sampled(T,M,c,field,derivatives(T,new),oh,mask)
        np.testing.assert_allclose(y,obs,equal_nan=True)
        return a.sum(axis=2)
    j = list(VMR).index("CO2")
    q = lines[j]
    p = atm["pressure_bar"]
    nu = (q[0][-1]*p[0]-q[0][0]*p[-1])/(p[0]-p[-1])
    i, = np.where(abs(nu-NU)<2.e-7)[0]
    alt = lines.copy()
    alt[j] = tuple(np.delete(z,i,axis=1) for z in q)
    k = f"{c}{M}_{T}_earth"
    frozen = data.copy()
    frozen[k] = data[k]+C*(np.log1p(data["bvc"][:,None]/C)-np.log1p(data["bvc"].mean()/C))
    a = [ref.sum(axis=2),design(alt),design(lines,frozen)]
    # Shift only the catalogued line, before evaluating transmission and the LSF.
    offsets = np.arange(-20,21,1)
    for dv in offsets:
        center = q[0].copy()
        center[:,i] *= np.exp(-dv/C)
        alt[j] = (center,*q[1:])
        a.append(design(alt))
    return v,y,np.stack(a,axis=-1),offsets


def test(c,data,lines,oh,atm,coeff,check,ax):
    groups = [data["day"]==n for n in np.unique(data["day"])]
    bvc = np.array([data["bvc"][i].mean() for i in groups])
    v,y,design,offset = sample(c,data,lines,oh,atm,groups)
    rows = []
    for src in "AB":
        beta = coeff[(coeff.order==M)&(coeff.component==src)][MODES].values
        pred = np.einsum("ijkl,ik->ijl",design,beta)
        z = np.concatenate([y,pred],axis=2)
        rng = np.random.default_rng(1638)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore",RuntimeWarning)
            x = np.array([np.nanmean(z[i],axis=0) for i in groups])
            x[:,np.isfinite(x[:,:,0]).sum(axis=0)<10] = np.nan
            s = scores(x)
            a = x[:,:,:3]
            idx = np.arange(len(groups))
            jack = np.array([scores(a[idx!=i]) for i in idx])
            boot = np.array([scores(a[rng.choice(idx,len(idx))]) for _ in range(2000)])
            view = changes(a)
        prior = check[(check.training==src)&(check.component==c)&(check.nu==NU)]
        np.testing.assert_allclose(s[:2],prior[["full","without"]].values[0],atol=1.e-7)
        np.testing.assert_allclose(s[3:][offset==0],s[0])
        lo,hi = np.percentile(boot[:,0]-boot[:,1],[2.5,97.5])
        row = dict(component=c,training=src,full=s[0],omit=s[1],constant_bvc=s[2],
                   min_jackknife_delta=np.min(jack[:,0]-jack[:,1]),lo=lo,hi=hi,
                   best_shift=offset[s[3:].argmax()])
        print(row,flush=True)
        rows.append(pd.DataFrame(dict(**row,shift=offset,r2=s[3:])))
        if src==c:
            continue
        rv = read_order(c,M)[-1]
        track = C*(np.log(1.e4/T/NU)+np.log1p(bvc/C)-np.log1p(rv/C))
        sort = np.argsort(bvc)
        for a,img in zip(ax[:3],[view[:,:,0],view[:,:,1],view[:,:,0]-view[:,:,1]]):
            graph = a.imshow(img[sort],aspect="auto",cmap="RdBu_r",vmin=-.10,vmax=.10,
                         origin="lower",extent=[v[0]-1,v[-1]+1,-.5,len(sort)-.5])
            a.plot(track[sort],idx,"k:",lw=1.2,alpha=.85)
            a.set_xticks([-30,-15,0,15,30])
        ax[0].set_ylabel(f"Luhman 16{c}\nNight sorted by BVC")
        ax[1].text(.03,.95,f"Trained on {src}",va="top",transform=ax[1].transAxes,fontsize=9)
        a = ax[3]
        a.plot(offset,s[3:],color="#176257",lw=2)
        a.scatter([0],[s[0]],color="#176257",zorder=3,label="Catalog")
        a.axhline(s[1],ls="--",color="#993a2a",label="Omitted")
        a.axhline(s[2],ls=":",color=".3",label="Fixed BVC")
        a.set_ylabel("Nightly $R^2$")
        a.set_ylim(-1.5,.6)
        a.tick_params(labelleft=True)
    return rows,graph


if __name__=="__main__":
    data = dict(np.load("data/native.npz"))
    coeff = pd.read_csv("mceg/evidence/foreground_fit.csv")
    check = pd.read_csv("mceg/evidence/atmospheric_lines.csv")
    oh = np.loadtxt("data/rousselot.dat")
    atm = np.load("data/hitran/standard_atmosphere.npz")
    params = [parameters(s,atm) for s in VMR]
    lines = [tuple(z[:,abs(q[0][0]-1.e4/T)<6.] for z in q) for q in params]
    fig,axes = plt.subplots(2,4,figsize=(12,6.1),layout="constrained")
    for a,name in zip(axes[0],["Observed changes","Sky prediction","Remaining changes","CO₂ line shift"]):
        a.set_title(name)
    rows = []
    for c,ax in zip("AB",axes):
        part,graph = test(c,data,lines,oh,atm,coeff,check,ax)
        rows.extend(part)
    axes[0,3].legend(loc="lower left",fontsize=8)
    for a in axes[1,:3]:
        a.set_xlabel("Stellar velocity (km/s)")
    axes[1,3].set_xlabel("CO₂ offset (km/s)")
    fig.colorbar(graph,ax=axes[:,:3],orientation="horizontal",shrink=.6,aspect=45,
                 label="Change in normalized flux")
    fig.suptitle("2.07405 µm    |    Dotted track of terrestrial CO₂ P(38)e    |    29 nights")
    pd.concat(rows).to_csv("co2_track.csv",index=False,float_format="%.9g")
    fig.savefig("co2_track.pdf")
    fig.savefig("co2_track.png",dpi=145)
