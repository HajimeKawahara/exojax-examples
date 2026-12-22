"""Test how two laboratory methane width prescriptions transfer to the K band."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from disk import integrate,rings
from exojax.rt.emis import ArtEmisPure
from mm_opacity import weak
from trace_opacity import absorption,read,widths

TEMP = np.array([296,463,681,894,1098])
ATM = 1.01325
FILES = {77:("slabMM","slabMM"),79:("depth79","grad79MM"),
         81:("depth81","gradNH"),83:("depth83","grad83")}


def measurements():
    # Yousefi et al. 2021, Tables S1 through S6. Use the observed widths.
    def read_table(i):
        return pd.read_csv(f"data/S0022407321000509-mmc{i}.zip",skiprows=3)
    ref = read_table(1)
    rows = []
    for i,t in enumerate(TEMP):
        d = read_table(i+2)
        d.columns = ["line","nu","err","s","ds","gamma","dg","shift","dd"]
        invalid = (d.gamma<=0.)|(d.s<=0.)
        excluded = invalid.sum()
        d = d[~invalid]
        j = d.line.str.extract(r"\((\d+)\)")[0].astype(int)
        assert (d.gamma>0.).all() and j.max()<=18
        observed,model,published = ref.iloc[:,7+3*i:10+3*i].values.T
        inconsistent = sum(abs(observed-model-published)>.0005)
        for k in range(17):
            near = d[abs(j-k)<=1]
            rows.append(dict(t=t,j=k,lines=len(d),shifts=d["shift"].count(),
                inconsistent=inconsistent,excluded=excluded,neighbors=len(near),gamma=near.gamma.median(),
                shift=d["shift"].median(),low=d["shift"].quantile(.16),high=d["shift"].quantile(.84)))
    return pd.DataFrame(rows)


def h2(table,temp,j,law):
    if law=="nu3":
        # Gharib-Nezhad et al. Eq. 8 and Table 6. Do not extend the J polynomial.
        x = np.minimum(j,18)
        a = .066+.0008*x-.00014*x**2
        n = .520+.029*x-.00290*x**2
        return a*(300./temp[:,None])**n/ATM
    assert law in ("power","flat")
    q = table.pivot(index="t",columns="j",values="gamma")
    # Use the nearest table at either end and bracket the hot extrapolation.
    g = np.stack([np.interp(np.log(temp),np.log(q.index),np.log(q[k])) for k in q],axis=1)
    scale = np.maximum(temp/q.index.max(),1.)**(-.5 if law=="power" else 0.)
    return np.exp(g[:,np.minimum(j,16)])*scale[:,None]/ATM


def coefficients():
    table = measurements()
    for i,t in enumerate(TEMP):
        use = table.t==t
        train = table[~use]
        temp = np.array([t])
        model = SimpleNamespace(bg=dict(temp=temp,pressure=np.ones(1),h2=1.))
        table.loc[use,"archive"] = ATM*widths(model,"CH4",np.arange(17))[0]
        for law in ("nu3","power","flat"):
            table.loc[use,law] = ATM*h2(train,temp,np.arange(17),law)[0]
    return table


def shift(x,tau,step):
    # Apply a common displacement to the summed methane opacity in each layer.
    grid = np.log(x)
    ix = np.log(x[None,:]-step[:,None])
    pos = (ix-grid[0])/(grid[1]-grid[0])
    return np.maximum(0.,np.array([map_coordinates(y,z[None,:],mode="nearest")
                                   for y,z in zip(tau,pos)]))


def build(c,m,laws):
    layer,name = FILES[m]
    data = np.load(f"data/{layer}_{c}_layers.npz")
    ref = np.load(f"data/{name}_{c}.npz")
    x,t,p,vmr,units = [data[k] for k in ("grid","temp","pressure","vmr","units")]
    native = data["ch4"]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    ring = rings(art.mus,art.weights,.75,data["spin"])
    def emit(tau):
        total = data["opacity"]-native+tau
        assert total.min()>-1.e-9
        return integrate(np.asarray(art.run_intensity(total.clip(0.),t)),ring)[::-1]
    base = emit(native)
    norm = np.quantile(base,.8)
    def delta(tau):
        return (emit(tau)-base)/norm
    np.testing.assert_allclose(base/norm,ref["flux"]+(ref["all"] if m==81 else 0.),atol=1.e-9)
    out = dict(grid=ref["grid"],flux=base/norm,reduced=delta(.75*native),none=delta(0.))
    if m==81:
        out.update(revert=-ref["all"],blend_water=.5*ref["water_w24"],blend_nh3=ref["nh3"])
    else:
        np.testing.assert_allclose(out["none"],ref["no_ch4"],atol=1.e-9)
        for k in ("w24","no_nh3","no_minor","no_h218o","no_h2s"):
            out["blend_"+k] = .5*ref[k]
    a = pd.read_csv("mceg/evidence/h2_methane.csv")
    med = a.groupby("t")["shift"].first()
    step = np.interp(t,med.index,med)*.85*p/ATM
    assert abs(shift(x,native,0.*step)-native).max()<1.e-7
    out.update(displace=delta(shift(x,native,step)),oppose=delta(shift(x,native,-step)))
    o = SimpleNamespace(grid=x,bg=dict(temp=t,pressure=p,h2=.85),units=units)
    helium = SimpleNamespace(bg=dict(temp=t,pressure=.15*p,h2=0.))
    blocks = range(int((x[0]-9)//100),int((x[-1]+9)//100)+1)
    strong = read("CH4",x)
    bins,s,_ = weak(blocks)
    def depth(d,table,law):
        # trace_opacity extends the constant-log grid by a finite integer count.
        count = int(9./(x[1]-x[0]))
        limits = x[0]*np.exp(np.array([-count,len(x)+count+len(x)%2-1])*np.log(x[1]/x[0]))
        j = d.jl[d.nu.between(*limits)].values
        original = widths(o,"CH4",j)
        new = widths(helium,"CH4",j)+.85*p[:,None]*h2(a,t,np.arange(j.max()+1),law)
        return vmr[5]*absorption(o,"CH4",d,width=new/original,table=table)
    for law in laws:
        tau = depth(strong,None,law)+depth(bins,lambda u:s(np.clip(u,750.,2000.)),law)
        out[law] = delta(tau)
        if law=="power":
            out["both"] = delta(shift(x,tau,step))
            out["joint"] = delta(.75*tau)
        print(c,law,len(strong),max(abs(out[law])),flush=True)
    return out


if __name__=="__main__":
    name,*args = sys.argv[1:]
    if not args:
        coefficients().to_csv(name+".csv",index=False,float_format="%.10g")
    else:
        m,component,*laws = args
        for c in component:
            np.savez_compressed(f"{name}_{c}.npz",**build(c,int(m),laws))
