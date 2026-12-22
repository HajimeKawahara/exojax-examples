"""Measure the A/B contrast across overlapping orders before atmospheric modeling."""

import numpy as np
import pandas as pd

from check_atlas import C,read_order

E = "mceg/evidence/"
V = np.arange(-90.,61.,2.)
SITES = {81:2.18466,100:1.78081,118:1.51877}


def sample(x,y,ok):
    # Interpolate log flux only between usable pixels and never extrapolate.
    assert np.all(np.diff(x)>0.)
    z = np.log(np.where(ok&(y>0.),y,np.nan))
    return np.interp(V,x,z,left=np.nan,right=np.nan)


def inputs(m,t,z,log,orders,slit,wave,c):
    w,f,e,p,good,_,rv = read_order(c,m)
    v = C*np.log(w/t)
    yield ("atlas",0,0),sample(v,f,good)
    yield ("fit",0,0),sample(v,p,good)
    key = f"{c}{m}_{t}_"
    for i,(x,y,err) in enumerate(zip(*[z[key+k] for k in ("v","flux","err")])):
        u = x+C*np.log1p(rv/C)
        yield ("epoch",i,z["day"][i]),sample(u,y,(err>0.)&(err<.25))
    j, = np.flatnonzero(orders==m)
    for r in log.itertuples():
        x = C*np.log(wave[r.Index,j]/t)+r.bvc
        y,err,ap = slit[r.Index,int(c=="A")]
        use = (err>0.)&(y>4.*err)
        for name,a in [("slit",y),("aperture",ap)]:
            yield (name,r.Index,r.civil),sample(x,a,use)


def compare(m,t,z,log,orders,slit,wave):
    # A and B at the same barycentric wavelength have the same standard.
    center = np.mean([read_order(c,k)[-1] for c in "AB" for k in (m,m+1)])
    data = {}
    for k in (m,m+1):
        h = slit[str(k)]
        for c in "AB":
            data[k,c] = dict(inputs(k,t,z,log,orders,h,wave,c))
    keys = list(data[m,"A"])
    assert all(list(d)==keys for d in data.values())
    for key in keys:
        kind,i,day = key
        for shift in [-2.,0.,2.]:
            def difference(c):
                return np.interp(V+shift,V,data[m+1,c][key],left=np.nan,right=np.nan)-data[m,c][key]
            a,b = difference("A"),difference("B")
            v = V-center
            valid = np.isfinite(a+b)
            core = valid&(abs(v)<=6.)
            for lo,hi in [(-75.,-32.),(-88.,-49.),(-58.,-22.)]:
                side = valid&(v>=lo)&(v<=hi)
                if side.sum()<7 or core.sum()<2:
                    continue
                def contrast(y):
                    return np.median(y[core])-np.median(y[side])
                yield dict(target=t,red=m,blue=m+1,source=kind,index=i,day=day,
                           link=log.at[i,"atlas_index"] if kind in ("slit","aperture") else i,
                           shift=shift,lo=lo,hi=hi,central=core.sum(),side=side.sum(),
                           A=contrast(a),B=contrast(b),double=contrast(a-b))


if __name__=="__main__":
    native = np.load("data/native.npz")
    log = pd.read_csv(E+"rrSpring_archive.csv")
    ids = pd.read_csv(E+"rrSlit_templates.csv").query("method=='coadd'").set_index("file")
    for r in log.itertuples():
        assert ids.at[r.file+".high","ratio"]>1.>ids.at[r.file+".low","ratio"]
        if r.atlas_index>=0:
            assert abs(native["bvc"][r.atlas_index]-r.bvc)<.1
    rr = np.load("data/rrSpring.npz")
    slit = np.load("data/rrSlit.npz")
    waves = rr["spectra"][:,:,0]
    rows = [r for m,t in SITES.items() for r in compare(m,t,native,log,rr["orders"],slit,waves)]
    pd.DataFrame(rows).to_csv("edge_contrast.csv",index=False,float_format="%.10g")
