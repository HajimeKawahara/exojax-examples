"""Vary the rotational interval and H2 mixing scale around three CO bandheads."""

import sys

import numpy as np
import pandas as pd
from scipy.constants import Boltzmann,speed_of_light
from scipy.special import voigt_profile

from catalog import carbon_monoxide
from co_mixing import ArtEmisPure,CO,Patm,hcperk,integrate,line_parameters,profile,rings
from co_rates import table


def rates(d,t,p,extend):
    # Use the lower rotational ladder as in the laboratory comparison.
    # Above J=40 compare fixed rates with the local trend from J=32 to 40.
    j = d.jl.to_numpy()
    rho = (2*j+1)*np.exp(-d.el.to_numpy()*hcperk/t)
    a,b = np.tril_indices(len(j),-1)
    mask = j[a]-j[b]<=16
    a,b = a[mask],b[mask]
    step = j[a]-j[b]
    temp,x = table()
    assert temp[0]<=t<=temp[-1]
    i = np.searchsorted(temp,t)-1
    f = (t-temp[i])/(temp[i+1]-temp[i])
    value = (1.-f)*x[:,:,i]+f*x[:,:,i+1]
    k = value[np.minimum(j[a],40),step]
    if extend:
        k *= (value[40,step]/value[32,step])**(np.maximum(j[a]-40,0)/8.)
    density = .85*p*1.e5/(Boltzmann*t)*1.e-6
    w = np.zeros((len(j),len(j)))
    w[a,b] = -density*k*np.sqrt(rho[a]/rho[b])/(2*np.pi*speed_of_light*100.)
    return w+w.T


def depths(z,bands=range(3),stored_positions=False):
    fit = pd.read_csv("mceg/evidence/co_lab.csv").query("model=='yang' and test=='all'")
    scale = fit.groupby("sample").beta.mean()
    beta = scale["checked"]
    # The small scale uses only R measurements with matched frequencies.
    lab = pd.read_csv("mceg/evidence/co_lab.csv")
    low = lab.query("model=='yang' and test=='P' and sample=='checked'").beta.mean()
    models = dict(lab=beta,labels=scale["labels"],small=low,flat=beta,pressure=0.,both=beta,short=beta)
    x,t,p,units = [z[k] for k in ("grid","temp","pressure","units")]
    out = {k:np.zeros_like(z["co"]) for k in models}
    out.update({k:np.zeros_like(z["co"]) for k in ["narrow","wide"]})
    levels = np.loadtxt(CO+".states.bz2",usecols=[1,4])
    d = carbon_monoxide()
    u,l = levels[d.u-1],levels[d.l-1]
    d = d.assign(nu=d.nu if stored_positions else u[:,0]-l[:,0],band=l[:,1],dv=u[:,1]-l[:,1])
    logs = []
    for band in bands:
        lines = d[(d.ju>d.jl)&(d.band==band)&(d.dv==2)&d.jl.between(35,65)].sort_values("jl")
        np.testing.assert_array_equal(lines.jl,np.arange(35,66))
        nu,s,sigma,gamma = line_parameters(lines,CO,t,p)
        assert lines.S.min()>1.e-25 and nu.min()>x[0]-15.
        mask = (x>=nu.min()-10.)&(x<nu.max()+10.)
        dist = x[mask,None]-nu
        selected = lines.jl.between(42,58).values
        for i,temp in enumerate(t):
            depth = voigt_profile(dist,sigma[i],gamma[i])*s[i]
            keep = abs(dist)<np.where(lines.S>=1.e-24,10.,4.)
            ref = (depth*keep).sum(axis=1)
            for name,factor in [("narrow",.75),("wide",1.25)]:
                new = voigt_profile(dist,sigma[i],gamma[i]*factor)*s[i]
                out[name][i,mask] += units[i]*z["vmr"][1]*((new*keep).sum(axis=1)-ref)
            k = rates(lines,temp,p[i],True)
            for name,b in models.items():
                use = selected if name=="short" else np.ones(len(lines),bool)
                w = k if name!="flat" else rates(lines,temp,p[i],False)
                g = gamma[i,use]
                off = b*w[use][:,use]
                ratio = np.linalg.eigvalsh(-off/np.sqrt(np.outer(g,g)))[-1]
                assert 0.<=ratio<1.
                # The common red shift is a sensitivity proxy. Keep it
                # separate from the coherence-transfer response.
                shift = -.004*.85*p[i]/Patm*np.sqrt(296./temp) if name in ["both","pressure"] else 0.
                sig = sigma[i,use].mean()
                base = voigt_profile(dist[:,use],sig,g)@s[i,use]
                new = profile(x[mask],nu[use]+shift,s[i,use],sig,np.diag(g)+off)
                part = (depth[:,use]*keep[:,use]).sum(axis=1) if name=="short" else ref
                out[name][i,mask] += units[i]*z["vmr"][1]*part*(new/base-1.)
                logs.append(dict(band=band,pressure=p[i],temperature=temp,proposal=name,
                                 beta=b,radius=ratio,shift=shift))
        print(band,flush=True)
    return out,pd.DataFrame(logs)


def make(c):
    z = dict(np.load(f"data/slabMM_{c}_layers.npz"))
    parent = dict(np.load(f"data/slabMM_{c}.npz"))
    compare = dict(np.load(f"data/condMM_{c}.npz"))
    x,t,p = (z[k] for k in ("grid","temp","pressure"))
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    np.testing.assert_allclose(art.pressure,p)
    kernel = rings(art.mus,art.weights,.75,z["spin"])
    def emit(dx):
        assert (z["co"]+dx).min()>=-1.e-9
        flux = art.run_intensity(z["opacity"]+dx,t)
        return integrate(np.asarray(flux),kernel)[::-1]
    ref = emit(0.)
    scale = np.quantile(ref,.8)
    np.testing.assert_allclose(ref/scale,parent["flux"],atol=1.e-10)
    base = compare["flux"]+compare["switch"]
    norm = np.quantile(base,.8)
    np.testing.assert_allclose(base/norm,parent["flux"],atol=1.e-10)
    out = {k:parent[k] for k in ["grid","flux","no_ch4"]}
    out.update(switch=-compare["switch"]/norm,mix=(compare["mix_switch"]-compare["switch"])/norm,
               blend_methane=.5*parent["no_ch4"],blend_minor=.3*parent["no_minor"],
               blend_water=.5*parent["w24"],blend_nh3=.5*parent["no_nh3"],
               blend_h2s=.5*parent["no_h2s"])
    delta,audit = depths(z)
    for key,depth in delta.items():
        out[key] = (emit(depth)-ref)/scale
        assert np.isfinite(out[key]).all()
    out["blend_width"] = .2*(out["wide"]-out["narrow"])
    print(c,audit.radius.max(),np.max(abs(out["lab"])),np.max(abs(out["lab"]-out["short"])))
    return out,audit.assign(component=c)


if __name__=="__main__":
    tag = sys.argv[1]
    audit = []
    for c in "AB":
        out,frame = make(c)
        np.savez_compressed(f"{tag}_{c}.npz",**out)
        audit.append(frame)
    pd.concat(audit).to_csv(tag+"_audit.csv",index=False,float_format="%.10g")
