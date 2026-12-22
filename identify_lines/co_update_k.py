"""Update 12CO and test whether nearby isotopic CO heads can mimic its shape."""

import sys

import numpy as np
import pandas as pd
from scipy.special import voigt_profile

from co_extent import rates
from co_mixing import ArtEmisPure,CO,integrate,line_parameters,profile,rings
from k_column import ISOTOPES,MASS,diatomic,share_widths,xs

E = "mceg/evidence/"


def mix(d,base,x,t,p,beta):
    # Use the original group and coupling prescription for every isotope.
    # The high-J and isotope transfer are both sensitivity tests.
    a = d[(d.vl==0)&(d.vu==2)&(d.ju>d.jl)&d.jl.between(35,65)].sort_values("jl")
    np.testing.assert_array_equal(a.jl,np.arange(35,66))
    nu,s,sigma,gamma = line_parameters(a,base,t,p)
    head = a.iloc[nu.argmax()]
    mask = (x>=nu.min()-10.)&(x<nu.max()+10.)
    dist = x[mask,None]-nu
    ref = xs(x,a,base,t,p)
    out = np.zeros_like(ref)
    for i,temp in enumerate(t):
        off = beta*rates(a,temp,p[i],True)
        width = gamma[i]
        sig = sigma[i].mean()
        w = np.diag(width)+off
        assert np.linalg.eigvalsh(w).min()>0.
        old = voigt_profile(dist,sig,width)@s[i]
        out[i,mask] = ref[i,mask]*(profile(x[mask],nu,s[i],sig,w)/old-1.)
    return out,dict(iso=base.split("__")[0].split("/")[-1],j=int(head.jl),nu=head.nu,
                    micron=1.e4/head.nu,beta=beta)


def bank(c,name):
    z = dict(np.load(f"data/slabMM_{c}_layers.npz"))
    ref = dict(np.load(f"data/slabMM_{c}.npz"))
    lab = dict(np.load(f"data/condReach_{c}.npz"))
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,.75,z["spin"])
    def emit(delta):
        tau = z["opacity"]+delta
        assert tau.min()>=-1.e-8
        return integrate(np.asarray(art.run_intensity(tau.clip(0.),t)),kernel)[::-1]
    f = emit(0.)
    norm = np.quantile(f,.8)
    np.testing.assert_allclose(f/norm,ref["flux"],atol=1.e-10)
    def render(delta):
        return (emit(delta)-f)/norm
    def column(d):
        return q[1]*z["units"]*xs(x,d,CO,t,p)
    a = pd.read_csv(E+"co_update.csv")
    d = a[a.nu.between(x[0]-15.,x[-1]+15.)]
    old = column(d)
    np.testing.assert_allclose(old,z["co"],rtol=1.e-7,atol=1.e-9)
    adjusted = d.assign(nu=d.position,el=d.energy)
    rate = column(d.assign(A=d.rate))-old
    full = column(adjusted.assign(A=d.rate))-old
    out = dict(grid=ref["grid"],flux=ref["flux"],rate=render(rate),
               position=render(column(adjusted)-old),revised=render(full))
    beta = pd.read_csv(E+"co_lab.csv").query(
        "model=='yang' and test=='all' and sample=='checked'").beta.mean()
    delta,info = mix(d,CO,x,t,p,beta)
    change = q[1]*z["units"]*delta
    use = abs(out["grid"]-299792.458*np.log(2.29338))<165.
    np.testing.assert_allclose(render(change)[use],lab["lab"][use],atol=1.e-8)
    out["lab"] = lab["lab"]
    out["rev_lab"] = render(change+full)
    log = [dict(**info,vmr=q[1])]
    # The baseline includes 13CO. Add only the two oxygen isotopes.
    for (iso,mass),tag,vmr in zip(ISOTOPES.items(),["c13","o18","o17"],
            [q[2],q[1]*10**(-3.15 if c=="A" else -3.09),
             q[1]*10**(-3.35 if c=="A" else -3.26)],strict=True):
        base = f"data/{iso}__Li2015"
        MASS[base] = mass
        share_widths(iso)
        lines,_ = diatomic(base,x)
        v = np.loadtxt(base+".states.bz2",usecols=4,dtype=int)
        u,l = np.loadtxt(base+".trans.bz2",usecols=(0,1),unpack=True,dtype=int)
        lines = lines.assign(vu=v[u[lines.index]-1],vl=v[l[lines.index]-1])
        tau = vmr*z["units"]*xs(x,lines,base,t,p)
        shift,info = mix(lines,base,x,t,p,beta)
        log.append(dict(**info,vmr=vmr))
        if tag=="c13":
            np.testing.assert_allclose(render(-tau),ref["no_minor"],atol=1.e-9)
            out["remove13"] = ref["no_minor"]
            out["half13"] = render(-.5*tau)
            out["extra13"] = render(.5*tau)
            tau = 0.
        else:
            out[tag] = render(tau)
        out[tag+"_lab"] = render(tau+vmr*z["units"]*shift)
    out.update({k:v for k,v in lab.items() if k.startswith("blend_")})
    np.savez_compressed(name+"_"+c+".npz",**out)
    return pd.DataFrame(log).assign(component=c)


if __name__=="__main__":
    name = sys.argv[1]
    log = pd.concat([bank(c,name) for c in "AB"])
    log.to_csv("co_heads_update.csv",index=False,float_format="%.12g")
    print(log.to_string(index=False))
