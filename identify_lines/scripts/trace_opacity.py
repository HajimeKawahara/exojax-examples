"""Compute hot molecular opacities with a separate high-accuracy position subset."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from exojax.database.core.broadening import doppler_sigma, gamma_natural, gamma_exomol
from exojax.opacity.initspec import init_modit
from exojax.opacity.modit.modit import xsvector_zeroscan

from blends import opacity
from catalog import C, partition, strengths
from hotparts import DIR, LISTS
from model import Order

MASS = {"NH3":17.02655,"CH4":16.03130}


def widths(model,gas,j):
    # Use the J''-averaged a0 coefficients with the last tabulated value
    # beyond the measured J range. Alternative global widths test sensitivity.
    h2 = model.bg["h2"]
    p,t = model.bg["pressure"],model.bg["temp"]
    gamma = np.zeros((len(t),j.max()+1))
    for partner,f in [("H2",h2),("He",1.-h2)]:
        path = DIR/(LISTS[gas].split("__")[0]+"__"+partner+".broad")
        rows = [line.split()[1:4] for line in path.read_text().splitlines() if line.startswith("a0")]
        a,n,j0 = np.array(rows,float).T
        np.testing.assert_array_equal(j0,np.arange(len(rows)))
        x = np.minimum(np.arange(gamma.shape[1]),len(rows)-1)
        gamma += gamma_exomol(f*p[:,None],t[:,None],n[x],a[x])
    return gamma


def absorption(model,gas,df,width=1.,nodes=32,table=None):
    grid,t = model.grid,model.bg["temp"]
    step = np.log(grid[1]/grid[0])
    n = int(9./(grid[1]-grid[0]))
    ext = grid[0]*np.exp(np.arange(-n,len(grid)+n+len(grid)%2)*step)
    pf = partition(str(DIR/LISTS[gas]))
    assert pf[0,0]<=t.min() and t.max()<=pf[0,-1]
    data = df[df.nu.between(ext[0],ext[-1])]
    if data.empty:
        return np.zeros_like(model.tau)
    nu,a,g,el,j = [data[k].values for k in ["nu","A","g","el","jl"]]
    cont,idx,res,pm = init_modit(nu,ext)
    sigma = np.asarray(doppler_sigma(res,t,MASS[gas]))
    gamma = widths(model,gas,j)*width
    natural = np.asarray(gamma_natural(a))
    result = []
    for i,temp in enumerate(t):
        s = strengths(temp,a,g,nu,el,pf) if table is None else table(temp)[data.index]
        ng = (gamma[i,j]+natural)*res/nu
        mesh = np.geomspace(ng.min()*.99,ng.max()*1.01,nodes)
        row = xsvector_zeroscan(cont,idx,res,pm,sigma[i],ng,s,ext,mesh)
        result.append(np.asarray(row)[n:n+len(grid)])
    xs = np.array(result)
    assert np.isfinite(xs).all() and xs.max()>0.
    return np.maximum(xs,0.)*model.units


def read(gas,grid):
    lo,hi = grid[0]-9.,grid[-1]+9.
    rows = []
    for b in range(int(lo//100),int(hi//100)+1):
        with np.load(f"data/{gas}_{b}.npz") as z:
            use = (z["nu"]>=lo)&(z["nu"]<=hi)
            rows.append(pd.DataFrame({k:z[k][use] for k in z.files}))
    return pd.concat(rows,ignore_index=True)


def main(gas,m):
    tag = f"trace{gas}_{m}"
    targets = pd.read_csv("table4.csv").rest_um.unique()
    if m in (87,89):
        targets = pd.read_csv("anchors.csv").query("order==@m").target.unique()
    for c in "AB":
        model = Order(c,m)
        out = dict(grid=model.grid,temp=model.bg["temp"],pressure=model.bg["pressure"])
        if gas=="HITEMP":
            out["full"] = opacity(model,"CH4")
        else:
            d = read(gas,model.grid)
            if c=="A":
                pf = partition(str(DIR/LISTS[gas]))
                d["s"] = strengths(1300.,d.A.values,d.g.values,d.nu.values,d.el.values,pf)
                rows = []
                for t in targets:
                    if not d.nu.min()-.2<=1.e4/t<=d.nu.max()+.2:
                        continue
                    v = C*np.log(1.e4/t/d.nu)
                    near = abs(v)<55
                    if near.any():
                        rows.append(d[near].assign(target=t,v=v[near]).nlargest(30,"s"))
                pd.concat(rows).to_csv(tag+"_lines.csv",index=False,float_format="%.12g")
            precise = d.unc<=.01
            for key,keep in [("precise",precise),("other",~precise)]:
                out[key] = absorption(model,gas,d[keep])
                print(m,c,gas,key,keep.sum(),out[key].max(),flush=True)
            out["full"] = out["precise"]+out["other"]
        np.savez_compressed(tag+"_"+c+".npz",**out)
        print(c,m,gas,out["full"].max(),flush=True)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]))
