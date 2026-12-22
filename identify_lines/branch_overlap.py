"""Compare the strongest water lines near the CO bands with shifted windows."""

import numpy as np
import pandas as pd

from catalog import BASE, C, CO, carbon_monoxide, partition, states, strengths, water


def sample(a,x,same,m,sites,temp,radius):
    # Translate both sites together and keep the complete search windows in the order.
    y = C*np.log(sites.target.to_numpy())
    grid = C*np.log(1.e4/np.load(f"data/op_A{m}.npz")["grid"][::-1])
    shifts = np.arange(np.ceil(grid.min()+100-y.min()),np.floor(grid.max()-100-y.max())+1.)
    assert len(shifts)>0 and shifts.min()<=0<=shifts.max()
    z = (np.r_[0.,shifts][:,None]+y).ravel()
    lo,hi = x.searchsorted(z-radius),x.searchsorted(z+radius,side="right")
    assert np.all(hi>lo)
    s = np.asarray(strengths(temp,a.A.values,a.g.values,a.nu.values,a.el.values,partition(BASE)))
    peak = np.array([i+s[i:j].argmax() for i,j in zip(lo,hi)]).reshape(-1,2)
    k = peak[0]
    p = peak[1:]
    ok = same[p]
    bright = (s[p]>=5.e-23).all(axis=1)
    return k,dict(order=m,temp=temp,radius=radius,shifts=len(p),
                  matches=same[k].sum(),unique=len(np.unique(k)),fraction=ok.mean(),
                  both=ok.all(axis=1).mean(),shared=(p[:,0]==p[:,1]).mean(),
                  bright=bright.sum(),both_bright=ok[bright].all(axis=1).mean() if bright.any() else np.nan)


def main():
    a = pd.concat([water(b,1.e-26) for b in (42,43,44)]).sort_values("nu",ascending=False)
    x = C*np.log(1.e4/a.nu.to_numpy())
    q = states()["labels"]
    u,l = q[a.u],q[a.l]
    same = np.all(u-l==[0,0,1,1,2,-1],axis=1)&np.all(l[:,:3]==0,axis=1)
    co = carbon_monoxide()
    band = np.loadtxt(CO+".states.bz2",usecols=[4],dtype=int)
    co = co.assign(vu=band[co.u-1],vl=band[co.l-1]).query("vu-vl==2 and S>=1.e-25")
    cells,rows = [],[]
    for m,sites in pd.read_csv("mceg/evidence/open.csv").query("order<80").groupby("order"):
        assert len(sites)==2
        for t in (1100,1500,1800,2200):
            for r in (20,25,40,50,65):
                idx,info = sample(a,x,same,m,sites,t,r)
                cells.append(info)
                if (t,r)!=(1500,50):
                    continue
                for i,site in zip(idx,sites.itertuples()):
                    hit = a.iloc[i]
                    dv = C*np.log(hit.nu/co.nu)
                    j = abs(dv).idxmin()
                    line = co.loc[j]
                    rows.append(dict(**hit.to_dict(),order=m,region=site.region,target=site.target,
                                     offset=x[i]-C*np.log(site.target),branch=same[i],
                                     ka=l[i,4],kc=l[i,5],co_nu=line.nu,co_s=line.S,
                                     co_upper=line.vu,co_lower=line.vl,co_j=line.jl,co_dj=line.ju-line.jl,
                                     co_offset=dv[j]))
    pd.DataFrame(rows).to_csv("branch_open.csv",index=False,float_format="%.12g")
    pd.DataFrame(cells).to_csv("branch_background.csv",index=False,float_format="%.12g")


if __name__=="__main__":
    main()
