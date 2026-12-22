"""Compare Hargreaves et al. corrected Table 8 with two methane lists."""

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from blends import methane, strength
from catalog import C, partition, strengths
from mm_opacity import weak

DX = .0025
TEMPS = np.arange(500,1101,100)
BLOCKS = range(42,47)


def laboratory():
    d = pd.read_csv("data/HotCH4.tsv",sep="\t",comment="#").iloc[2:].copy()
    d["line"] = d.index-1
    for k in ("T","Int","sigma","Elow"):
        d[k] = pd.to_numeric(d[k],errors="coerce")
    assert len(d)==84568 and set(d.Q)==set("023H")
    assert (d.Int>0).all() and np.isfinite(d.sigma).all()
    np.testing.assert_array_equal(np.unique(d["T"]),TEMPS)
    # The same intensity can be listed several times within one resolution
    # element. Preserve the original rows for the alternative sum.
    a = d[d.Q!="H"].sort_values(["T","Int","sigma"])
    repeat = a.groupby(["T","Int"]).sigma.diff()<=.01
    d["repeat"] = d.index.isin(a.index[repeat])
    return d


def near(nu,centers):
    x = np.sort(np.asarray(centers))
    i = np.searchsorted(x,nu).clip(1,len(x)-1)
    return np.minimum(abs(x[i]-nu),abs(x[i-1]-nu))


def bands(block,lab,hit):
    # Revised state energies move some lines between the nominal blocks.
    first = round((100*block-20)/DX)
    grid = np.arange(first,first+round(140/DX))
    def binning(nu,s):
        idx = np.rint(nu/DX).astype(int)-first
        assert np.all((idx>=0)&(idx<len(grid)))
        a = np.bincount(idx,s,minlength=len(grid))
        np.testing.assert_allclose(a.sum(),s.sum(),rtol=1.e-8,atol=0.)
        return a
    w,table,_ = weak([block])
    pf = partition("data/exomol/12C-1H4__MM")
    z = np.load(f"data/CH4_{block}.npz")
    nu,A,g,el,unc = [z[k] for k in ("nu","A","g","el","unc")]
    precise = unc<=.01
    obs = lab[lab.Q.isin(["2","3"])]
    matched = near(nu,obs.sigma)<=.01
    def select(a):
        return (a>=100*block)&(a<100*(block+1))
    h = hit[select(hit.wav)]
    for temp in TEMPS:
        t = temp+273.15
        a = lab[(lab["T"]==temp)&select(lab.sigma)]
        data = {}
        for name,b in dict(raw=a,unique=a[~a.repeat],secure=a[(a.Q!="0")&~a.repeat],
                           measured=a[(a.Q!="H")&~a.repeat],insert=a[a.Q=="H"]).items():
            data[name] = binning(b.sigma.to_numpy(),b.Int.to_numpy())
        data["hit"] = binning(h.wav.to_numpy(),strength(h,t))
        s = strengths(t,A,g,nu,el,pf)
        assert (s>=0.).all() and np.isfinite(s).all()
        data["precise"] = binning(nu[precise],s[precise])
        m = ~precise&matched
        data["near"] = binning(nu[m],s[m])
        data["other"] = binning(nu,s)-data["precise"]
        data["weak"] = binning(w.nu.to_numpy(),table(t))
        yield pd.DataFrame(data,index=grid)


def check(grid,d,temp,sites):
    v = C*np.log(1.e4/sites[:,None]/grid)
    controls = (abs(v)>110.).all(axis=0)&(grid>4211.)&(grid<4689.)
    d["mm"] = d.precise+d.other+d.weak
    d["matched"] = d.precise+d.near+d.weak
    d["known"] = d.precise+d.weak
    d["catalog"] = d.precise
    d = d.drop(columns="precise")
    y = d.to_numpy().T*1.e22
    background = gaussian_filter1d(y,1./DX,axis=1)
    for sigma in [.025,.12,.18]:
        response = gaussian_filter1d(y,sigma/DX,axis=1)
        hp = response-background
        for b in BLOCKS:
            mask = controls&(grid>=b*100)&(grid<(b+1)*100)
            for source in ["unique","raw","secure"]:
                a = hp[d.columns.get_loc(source)]
                for model in ["mm","hit","known","matched","catalog"]:
                    r = hp[d.columns.get_loc(model)]
                    x,z = a[mask],r[mask]
                    amp = (x@z)/(z@z)
                    common = dict(celsius=temp,sigma=sigma,block=b,source=source,model=model,
                                  scale=amp,corr=(x@z)/np.linalg.norm(x)/np.linalg.norm(z))
                    for t,f in zip(sites,v):
                        if int(100./t)!=b:
                            continue
                        center,local = abs(f)<7.,abs(f)<35.
                        yield dict(**common,target=t,lab=a[center].mean()/DX,
                                   predicted=amp*r[center].mean()/DX,
                                   error=np.mean(((amp*r[local]-a[local])/DX)**2)**.5,
                                   control=np.mean(((amp*z-x)/DX)**2)**.5,
                                   **{k:q[center].mean()/DX for k,q in zip(d.columns,response)})


def main():
    lab = laboratory()
    hit = methane()
    sites = pd.read_csv("mceg/evidence/open.csv").target.to_numpy()
    sites = np.unique(np.r_[sites,2.352295,2.352876,2.323068,2.282453,2.292486])
    use = sites[(1.e4/sites>4205)&(1.e4/sites<4695)]
    data = [[] for t in TEMPS]
    for b in BLOCKS:
        for a,f in zip(data,bands(b,lab,hit)):
            a.append(f)
        print(b,flush=True)
    results = []
    for t,parts in zip(TEMPS,data):
        d = pd.concat(parts).groupby(level=0).sum()
        d.index = d.index*DX
        d = d.loc[4200.:4700.]
        results.extend(check(d.index.to_numpy(),d,t,use))
    s = pd.DataFrame(results)
    assert np.isfinite(s.select_dtypes(include="number")).all().all()
    s.to_csv("hot_cross_scores.csv",index=False,float_format="%.10g")
    rows = []
    for t in sites:
        v = C*np.log(1.e4/t/lab.sigma)
        idx = abs(v)<55.
        if idx.any():
            rows.append(lab[idx].assign(target=t,v=v[idx]))
    pd.concat(rows).to_csv("hot_cross_lines.csv",index=False,float_format="%.11g")
    print(len(lab),lab.repeat.sum(),len(s))


if __name__=="__main__":
    main()
