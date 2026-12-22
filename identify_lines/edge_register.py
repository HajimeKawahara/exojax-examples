"""Check pair membership, trace orientation, and velocity offsets off the test lines."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from edge_contrast import C, E, V, SITES, read_order, sample
from epochs import exposures


def matched(log):
    table = pd.read_csv("data/reduced_log.csv",low_memory=False).set_index("FILENAME")
    links = pd.read_csv(E+"standard_links.csv").set_index("file")
    for r in log.itertuples():
        block = table.loc[r.file.split(".")[0]+".fits"]
        names = [f"SDCH_{r.civil}_{int(i):04d}.fits" for i in block.FILES.split() if i!="999"]
        idx = links.loc[links.index.intersection(names),"index"].values
        if len(idx):
            assert len(idx)==2 and idx[0]==r.atlas_index
            yield r,idx


def highpass(y):
    valid = np.isfinite(y)
    def smooth(a):
        return gaussian_filter1d(a.astype(float),13.)
    weight = smooth(valid)
    return np.where(weight>.6,y-smooth(np.where(valid,y,0.))/weight.clip(.1),np.nan)


def register(m,t,archive,pairs,wave,slit,mask):
    spec,bvc,_ = exposures(archive,m)
    for r,idx in pairs:
        u = C*np.log(wave[r.Index]/t)+r.bvc
        region = (u>u[0]+160.)&(u<u[-1]-160.)
        for p in mask:
            region &= abs(u-C*np.log(p/t)-18.)>110.
        (b,eb,_),(a,ea,_) = slit[r.Index]
        keep = (a>10.*ea)&(b>10.*eb)&(ea>0.)&(eb>0.)
        raw = highpass(np.log(np.where(keep,a,1.)/np.where(keep,b,1.))*np.where(keep,1.,np.nan))
        for i in idx:
            assert abs(bvc[i]-r.bvc)<.1
            w,f,ef,g,eg = spec[i].T
            x = C*np.log(w/t)
            valid = (f>10.*ef)&(g>10.*eg)&(ef>0.)&(eg>0.)&(ef<.25)&(eg<.25)
            native = highpass(np.log(np.where(valid,f,1.)/np.where(valid,g,1.))*np.where(valid,1.,np.nan))
            # A swap changes the sign of the log ratio. Use identical pixels for every lag.
            lag = np.arange(-5.,5.1,.5)
            shifted = np.interp(u+lag[:,None],x,native,left=np.nan,right=np.nan)
            k = region&np.isfinite(raw)&np.all(np.isfinite(shifted),axis=0)
            if k.sum()<100:
                continue
            y = np.clip(np.vstack([raw,shifted])[:,k],-.25,.25)
            corr = np.corrcoef(y)[0,1:]
            yield dict(order=m,target=t,visit=r.Index,day=r.civil,epoch=i,n=k.sum(),
                       offset=np.median((x-u)[k]),zero=corr[len(lag)//2],peak=max(corr),
                       swapped=-min(corr),lag=lag[corr.argmax()])


def contrast(m,t,pairs,waves,traces,reg):
    center = np.mean([read_order(c,k)[-1] for c in "AB" for k in (m,m+1)])
    v = V-center
    grid = [-2.,0.,2.]
    for r,idx in pairs:
        profiles = {}
        for k in (m,m+1):
            x = C*np.log(waves[k][r.Index]/t)+r.bvc
            fit = reg.query("order==@k and visit==@r.Index")
            for j,(y,e,ap) in enumerate(traces[k][r.Index]):
                for shift in grid+[fit.lag.median()]:
                    profiles[k,j,shift] = sample(x+shift,y,(y>4.*e)&(e>0.))
            profiles[k,"lag"] = fit.lag.median()
        for da,db,mode in [(a,b,"grid") for a in grid for b in grid]+[(0.,0.,"register")]:
            def ratio(k):
                s = profiles[k,"lag"] if mode=="register" else 0.
                return profiles[k,1,s+da]-profiles[k,0,s+db]
            d = ratio(m+1)-ratio(m)
            ok = np.isfinite(d)
            core,side = ok&(abs(v)<=6.),ok&(v>=-75.)&(v<=-32.)
            if core.sum()>=2 and side.sum()>=7:
                yield dict(target=t,day=r.civil,visit=r.Index,first=idx[0],second=idx[1],
                           mode=mode,da=da,db=db,double=np.median(d[core])-np.median(d[side]))


if __name__=="__main__":
    log = pd.read_csv(E+"rrSpring_archive.csv")
    pairs = list(matched(log))
    assert len(set(np.concatenate([ids for _,ids in pairs])))==2*len(pairs)
    data = np.load("data/rrSpring.npz")
    waves = dict(zip(data["orders"],data["spectra"][:,:,0].swapaxes(0,1)))
    slit = np.load("data/rrSlit.npz")
    sites = {k:t for m,t in SITES.items() for k in (m,m+1)}
    traces = {m:slit[str(m)] for m in sites}
    mask = pd.read_csv("table4.csv").rest_um.values
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        reg = pd.DataFrame([q for m,t in sites.items()
                            for q in register(m,t,archive,pairs,waves[m],traces[m],mask)])
    reg.to_csv("edge_register.csv",index=False,float_format="%.9g")
    d = pd.read_csv(E+"edge_contrast.csv")
    published = d.query("source=='epoch' and shift==0 and lo==-75").set_index(["target","index"])
    rows = pd.DataFrame([q for m,t in SITES.items() for q in contrast(m,t,pairs,waves,traces,reg)])
    for col in ["first","second"]:
        rows[col+"_contrast"] = [published.at[(t,i),"double"] for t,i in zip(rows.target,rows[col])]
    rows.to_csv("edge_offsets.csv",index=False,float_format="%.9g")
