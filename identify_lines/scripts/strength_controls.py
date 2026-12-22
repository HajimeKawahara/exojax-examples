"""Compare 137511 with similar water lines and the coincident C-17O line."""

import sys

import numpy as np
import pandas as pd

from catalog import BASE,C,states,water
from check_atlas import read_order
from disk import integrate,rings
from exojax.rt.emis import ArtEmisPure
from k_column import MASS,diatomic,share_widths
from opacity import water_lines,xs

SITE = 2.34201
TEST = ["weak","strong","hitran","ucl","ht_weak","c17","no_minor","no_h218o","no_nh3","no_h2s"]
FREE = ["width","position","all_water","cool","no_ch4","HITEMP","co_column"]


def controls():
    a = pd.concat([water(i,5.e-23) for i in [42,43,44]],ignore_index=True)
    q = states()["labels"]
    u,l = q[a.u],q[a.l]
    same = np.all((u-l)==[0,0,1,1,2,-1],axis=1)&np.all(l[:,:3]==0,axis=1)
    d = a[same&(a.el<2500.)].copy()
    d["site"] = np.where(d.u==137511,SITE,1.e4/d.nu)
    d["ortho"] = d.g>2*(2*d.ju+1)
    ref = d.query("u==137511").iloc[0]
    d["distance"] = abs(np.log(d.S/ref.S))+abs(d.el-ref.el)/1000.+abs(d.jl-ref.jl)/3.
    reserved = list(pd.read_csv("table4.csv").rest_um)+list(pd.read_csv("anchors.csv").target)
    selected = []
    for m in [76,77,78]:
        n = 0
        for r in d.sort_values("distance").itertuples():
            if r.u!=137511 and np.min(abs(C*np.log(r.site/np.array(reserved))))<135.:
                continue
            edges = []
            for c in "AB":
                w,*_,rv = read_order(c,m)
                edges.extend(C*np.log([r.site/w[0]*(1.+rv/C),w[-1]/(1.+rv/C)/r.site]))
            if min(edges)<160.:
                continue
            selected.append((r.Index,m))
            reserved.append(r.site)
            n += 1
            if n==6:
                break
    idx,orders = zip(*selected)
    out = d.loc[list(idx)].assign(order=orders)
    assert out.site.is_unique and (out.u==137511).sum()==1
    return out


def build(prefix,c,a):
    z = np.load(f"data/slabMM_{c}_layers.npz")
    ref = np.load(f"data/slabMM_{c}.npz")
    source = np.load(f"data/condHot_{c}.npz")
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,.75,z["spin"])
    def emit(delta):
        tau = z["opacity"]+delta
        assert tau.min()>=0.
        return integrate(np.asarray(art.run_intensity(tau,t)),kernel)[::-1]
    f = emit(0.)
    norm = np.quantile(f,.8)
    out = {k:v for k,v in source.items() if k.startswith("blend_") or k in ["grid","flux","no_ch4","HITEMP"]}
    np.testing.assert_allclose(f/norm,out["flux"],atol=1.e-10)
    out.update({k:ref[k] for k in ["no_minor","no_h218o","no_nh3","no_h2s"]})
    def depth(frame,width=1.):
        return q[0]*z["units"]*xs(x,frame,BASE,t,p*width)
    line = depth(a)
    d = water_lines(x)
    cool = depth(d[d.el<2500.])
    warm = depth(d[d.el>=2500.])
    assert (cool-line).min()>-1.e-9
    base = "data/12C-17O__Li2015"
    MASS[base] = 29.
    share_widths("12C-17O")
    minor,_ = diatomic(base,x)
    assert len(minor[abs(minor.nu-4269.708274)<.0001])==1
    ratio = 10**(-3.35 if c=="A" else -3.26)
    isotope = q[1]*ratio*z["units"]*xs(x,minor,base,t,p)
    wings = pd.read_csv("mceg/evidence/wing_lines.csv").query("u==137511").iloc[0]
    primary = depth(a[a.u==137511])
    swap = np.load(f"data/slabCO_{c}_layers.npz")["ch4"]-z["ch4"]
    changes = dict(weak=-.1*line,strong=.1*line,ht_weak=swap-.1*line,
                   hitran=(wings.A_ratio-1.)*primary,ucl=(wings.A_ucl/wings.A-1.)*primary,
                   width=depth(a,1.2)-line,position=depth(a.assign(nu=a.nu+.02))-line,
                   all_water=-.1*(cool+warm),cool=-.1*cool,c17=isotope,co_column=.1*z["co"])
    for name,delta in changes.items():
        out[name] = (emit(delta)-f)/norm
    mask = abs(out["grid"]-C*np.log(SITE))<30.
    print(c,ratio,*(f"{k}={abs(out[k][mask]).max():.6f}" for k in changes),flush=True)
    np.savez_compressed(f"{prefix}_{c}.npz",**out)


if __name__=="__main__":
    table = controls()
    table.to_csv("strength_controls.csv",index=False,float_format="%.13g")
    for c in "AB":
        build(sys.argv[1],c,table)
