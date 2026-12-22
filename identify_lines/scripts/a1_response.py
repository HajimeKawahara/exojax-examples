"""Test the Table A1 standards separately for the 2018 order ratios and Br gamma."""

from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from edge_register import matched
from epochs import C,exposures
from nod_contrast import E,ORDERS,predict
from rrisa import read


def compare(r,idx,raw,pair,nods,ref,flag):
    (b,eb,_),(a,ea,_) = pair
    with np.errstate(invalid="ignore",divide="ignore"):
        psf = np.log(a/b)
        noise = np.log(ea/eb)
    for i in idx:
        w,f,ef,g,eg = raw[i].T
        v = C*np.log(w/2.16681)-16.5
        use = (f>5.*ef)&(g>5.*eg)&(ef>0.)&(eg>0.)&(ef<.25)&(eg<.25)
        use &= (a>5.*ea)&(b>5.*eb)&(ea>0.)&(eb>0.)
        for j,width in enumerate((3,6,10)):
            low,high = nods[:,j].astype(float)
            ok = use&(low>0.)&(high>0.)
            def log(y,z):
                return np.log(np.where(ok,y,1.)/np.where(ok,z,1.))
            d = log(f,g)-psf
            e = log(ef,eg)-noise
            p = log(low,high)
            for guard in ("broad","local"):
                train = ok&(abs(v)<1150.)&((v < -260.)|(v > 110.))
                if guard=="local":
                    train = ok&(abs(v)<150.)&(abs(v)>35.)
                def remove(y):
                    return y-np.polynomial.Polynomial.fit(v[train],y[train],1)(v)
                y,u,q = map(remove,[d,e,p])
                test = ok&(abs(v)<=6.)
                assert test.sum()>=3 and train.sum()>30
                window = ok&(abs(v)<=50.)
                yield dict(visit=r.Index,epoch=i,source=ref,excluded=flag,half=width,
                           guard=guard,pixels=test.sum(),observed=y[test].mean(),
                           propagated=u[test].mean(),predicted=q[test].mean(),
                           residual=(y-q)[test].mean(),before=np.mean(y[window]**2),
                           after=np.mean((y-q)[window]**2))


if __name__=="__main__":
    archive = pd.read_csv(E+"nod_archive.csv").set_index("visit")
    a = pd.read_csv(E+"a1_groups.csv").set_index("index")
    log = pd.read_csv(E+"rrSpring_archive.csv")
    reg = pd.read_csv(E+"edge_register.csv").groupby(["order","visit"]).median(numeric_only=True)
    trace = pd.read_csv(E+"rrSlit_trace.csv").set_index(["order","file"])
    extra = Path("data/rrisa/SDCH_20180421_0037.tar.gz")
    table = pd.read_csv("data/reduced_log.csv",low_memory=False).set_index("FILENAME",drop=False)
    h,cal = read(extra,table.loc[extra.name.split(".")[0]+".fits"])
    assert h[1]=="HIP 41373" and int(h[2])==41
    with ZipFile("data/each_epoch_spectra.zip") as z:
        spec,_,_ = exposures(z,82)
    slit = np.load("data/rrSlit.npz")["82"]
    ratios,br,meta = [],[],[]
    for r,ids in matched(log):
        ref, = a.loc[ids,"standard"].unique()
        flag, = a.loc[ids,"flagged"].unique()
        orig = archive.loc[r.Index]
        name = orig.file.split(".")[0]
        if ref!=r.standard:
            assert r.Index==0
            name = "SDCH_20180421_0041"
        with np.load("data/nods/"+name+".npz") as data:
            if r.Index==0:
                np.testing.assert_array_equal(cal[:,0],data["wave"])
                np.testing.assert_array_equal(cal[:,5],data["combined"])
            else:
                assert str(data["sha"])==orig.sha256
            meta.append(dict(visit=r.Index,standard=ref,file=name,url=str(data["url"]),
                             sha256=str(data["sha"]),size=int(data["size"])))
            flux = data["flux"]
            ratios.extend(predict(r,data["wave"],data["centers"],flux,reg,trace))
            br.extend(compare(r,ids,spec,slit[r.Index],flux[list(ORDERS).index(82)],ref,flag))
    d = pd.DataFrame(ratios)
    k = ["visit","day","target","half","dv"]
    proxy = pd.read_csv(E+"nod_contrast.csv")
    paired = d.merge(proxy,on=k,suffixes=("","_rr"),validate="one_to_one")
    assert len(paired)==len(proxy)==len(d)
    np.testing.assert_allclose(paired.query("visit>0").full,paired.query("visit>0").full_rr)
    for name,df in [("a1_nods",pd.DataFrame(meta)),("a1_edges",paired),("a1_gamma",pd.DataFrame(br))]:
        df.to_csv(name+".csv",index=False,float_format="%.9g")
