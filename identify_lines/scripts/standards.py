"""Compare individual Brackett residuals with the public standard-star log."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from check_atlas import C,read_order
from epochs import exposures
from frames import native

REJECT = ["HIP 53836","HIP 52407"]


def links(archive):
    log = pd.read_csv("data/raw_log.csv",low_memory=False)
    log = log[log.FACILITY=="Gemini South"].set_index("FILENAME")
    files = sorted(p.split("/")[-1].replace("_2f.txt",".fits") for p in archive.namelist()
                   if "ascii_Horder04/" in p and p.endswith("_2f.txt"))
    raw = log.loc[files].copy()
    jd,bvc = [np.loadtxt(archive.open(f"each_epoch_spectra/{k}.txt")) for k in ("JDs","BVCs")]
    assert len(raw)==len(jd)==93 and raw.OBJNAME.str.contains("104915").all()
    np.testing.assert_allclose(raw.JD,jd,rtol=0.,atol=2.e-6)
    np.testing.assert_allclose(raw.BVC,bvc,rtol=0.,atol=2.e-6)
    reduced = pd.read_csv("data/reduced_log.csv",low_memory=False).set_index("FILENAME")
    spring = pd.read_csv("mceg/evidence/rrSpring_archive.csv")
    direct = {}
    for r in spring.itertuples():
        group = reduced.loc[r.file.split(".")[0]+".fits"]
        for i in map(int,group.FILES.split()):
            if i!=999:
                direct[f"SDCH_{r.civil}_{i:04d}.fits"] = r.standard
    # Standard identities here describe RRISA reductions. The nearest
    # standard in the raw log is only a proxy for the other observations.
    standards = log[log.OBJNAME.isin(spring.standard)]
    rows = []
    for j,(name,r) in enumerate(raw.iterrows()):
        std = standards[standards.CIVIL==r.CIVIL].copy()
        std["minutes"] = 1440.*abs(std.JD-r.JD)
        a = std.sort_values("minutes").drop_duplicates("OBJNAME")
        k = a.iloc[0]
        other = a.minutes.iloc[1] if len(a)>1 else np.nan
        star = direct.get(name,k.OBJNAME)
        rows.append(dict(index=j,file=name,civil=r.CIVIL,jd=r.JD,bvc=r.BVC,
                         standard=star,rrisa=name in direct,nearest=k.OBJNAME,dt=k.minutes,
                         next_dt=other,flagged=star in REJECT))
    return pd.DataFrame(rows)


def compare(archive,match,m,t,centers):
    spec,bvc,day = exposures(archive,m)
    wave = spec[:,:,0]
    rows,scores,profiles = [],[],[]
    for c in "AB":
        rv,_,err,r = native(spec,c,m,centers)
        x = C*np.log(wave/t)-C*np.log1p(rv/C)
        ok = np.isfinite(r+err)&(err>0)&(err<.25)&(abs(r)<.5)
        w,y,e,f,good,_,_ = read_order(c,m)
        v = C*np.log(w/t)-C*np.log1p(rv/C)
        core = abs(v)<=6
        for i in range(len(r)):
            use = (abs(x[i])<=6)&ok[i]
            if use.any():
                rows.append(dict(index=i,component=c,order=m,target=t,n=use.sum(),
                                 core=np.mean(r[i,use]),noise=np.median(err[i,use])))
        near = ((w>=2.16544)&(w<=2.16707)) if m==82 and t==2.16681 else abs(v)<=100.
        train = good&~near&(abs(v)>180)&(abs(v)<1300)
        # Use the local wings to put the published difference on the same
        # zero point for all subset reconstructions.
        p = np.polyfit(v[train],(y-f)[train],1)
        obs = y-f-np.polyval(p,v)
        # Native samples are never interpolated across masks or omitted edges.
        data,weights = [],[]
        for j in range(len(r)):
            observed = np.interp(v,x[j],np.where(ok[j],r[j],np.nan),left=np.nan,right=np.nan)
            error = np.interp(v,x[j],err[j])
            data.append(np.nan_to_num(observed))
            weights.append(np.where(np.isfinite(observed),1./np.hypot(error,.005)**2,0.))
        for label,mask in [("all",np.ones(len(r),bool)),("excluded",match.flagged),
                           ("other",~match.flagged),("linked",~match.flagged&match.rrisa)]:
            d,z = np.array(data)[mask],np.array(weights)[mask]
            mean = np.divide((d*z).sum(0),z.sum(0),out=np.full(len(w),np.nan),where=z.sum(0)>0)
            use = good&np.isfinite(mean)&near
            wing = use&(abs(v)>20)
            def statistic(g,q):
                return np.mean(g[q]) if q.any() else np.nan
            row = dict(order=m,component=c,target=t,subset=label,exposures=len(d))
            scores.append(dict(**row,n=use.sum(),measured=statistic(obs,core&use),
                              predicted=statistic(mean,core&use),rms=np.sqrt(statistic((obs-mean)**2,use)),
                              outside=np.sqrt(statistic((obs-mean)**2,wing))))
            profiles.append(pd.DataFrame(dict(**row,v=v[use],published=obs[use],prediction=mean[use])))
    return rows,scores,profiles


if __name__=="__main__":
    centers = pd.read_csv("table4.csv").rest_um
    cores,scores,profiles = [],[],[]
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        match = links(archive)
        for m,t in [(82,2.16681),(92,1.94519),(81,2.18466),(79,2.25475)]:
            a,b,c = compare(archive,match,m,t,centers)
            cores.extend(a)
            scores.extend(b)
            profiles.extend(c)
    for label,d in [("links",match),("cores",pd.DataFrame(cores).merge(match,on="index")),
                    ("subsets",pd.DataFrame(scores)),("profiles",pd.concat(profiles))]:
        d.to_csv("standard_"+label+".csv",index=False,float_format="%.12g")
