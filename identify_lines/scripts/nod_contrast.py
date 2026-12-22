"""Test spatial response at an order edge using both nods of a single standard."""

from pathlib import Path

import numpy as np
import pandas as pd

from edge_contrast import C,E,V,SITES,read_order,sample
from standard_nods import ORDERS,standards


def observations():
    rr = np.load("data/rrSpring.npz")
    spec = rr["spectra"]
    np.testing.assert_array_equal(ORDERS,rr["orders"])
    for r,name,url in standards():
        path = Path("data/nods")/(name+".npz")
        with np.load(path) as z:
            assert z["url"]==url
            np.testing.assert_array_equal(z["orders"],ORDERS)
            # The exact standard in the target product, including the wavelength grid.
            np.testing.assert_array_equal(z["wave"],spec[r.Index,:,0])
            np.testing.assert_array_equal(z["combined"],spec[r.Index,:,5])
            meta = dict(visit=r.Index,day=r.civil,standard=r.standard,file=name+".tar.gz",
                        sha256=str(z["sha"]),size=int(z["size"]),url=url)
            yield r,meta,z["wave"],z["centers"],z["flux"]


def predict(r,waves,centers,flux,reg,spatial):
    for m,t in SITES.items():
        center = np.mean([read_order(c,k)[-1] for c in "AB" for k in (m,m+1)])
        v = V-center
        for width,half in enumerate([3,6,10]):
            for dv in [-2.,0.,2.]:
                data = {}
                for k in (m,m+1):
                    j, = np.flatnonzero(ORDERS==k)
                    u = C*np.log(waves[j]/t)+r.bvc+reg.at[(k,r.Index),"lag"]+dv
                    b,a = flux[j,:,width]
                    ok = (a>0.)&(b>0.)
                    full = sample(u,a,ok)-sample(u,b,ok)
                    dy = centers[j,1,0]-centers[j,0,0]
                    factor = spatial.at[(k,r.file),"separation"]/dy
                    data[k] = dict(full=full,scaled=factor*full)
                # Upper / lower standard is divided out of the science ratio.
                d = {key:data[m][key]-data[m+1][key] for key in data[m]}
                ok = np.isfinite(d["full"])
                core = ok&(abs(v)<=6.)
                side = ok&(v>=-75.)&(v<=-32.)
                if core.sum()<2 or side.sum()<7:
                    continue
                yield dict(visit=r.Index,day=r.civil,target=t,half=half,dv=dv,
                           **{k:f[core].mean()-f[side].mean() for k,f in d.items()},
                           **{k+"_med":np.median(f[core])-np.median(f[side]) for k,f in d.items()})


if __name__=="__main__":
    reg = pd.read_csv(E+"edge_register.csv").groupby(["order","visit"]).median(numeric_only=True)
    spatial = pd.read_csv(E+"rrSlit_trace.csv").set_index(["order","file"])
    rows,source = [],[]
    for r,meta,waves,centers,flux in observations():
        source.append(meta)
        rows.extend(predict(r,waves,centers,flux,reg,spatial))
    obs = pd.read_csv(E+"edge_offsets.csv").query("mode=='register'").copy()
    obs["native"] = (obs.first_contrast+obs.second_contrast)/2.
    obs["change"] = obs.native-obs.double
    a = pd.read_csv(E+"edge_response.csv").query("mode=='align'").groupby("visit")
    g = a[["gain","noise","snr","slit"]].mean().reset_index()
    g["target"] = 1.78081
    d = pd.DataFrame(rows).merge(obs,on=["day","visit","target"],validate="many_to_one")
    d = d.merge(g,on=["target","visit"],how="left",validate="many_to_one")
    d.to_csv("nod_contrast.csv",index=False,float_format="%.9g")
    pd.DataFrame(source).to_csv("nod_archive.csv",index=False)
