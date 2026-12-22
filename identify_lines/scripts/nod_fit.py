"""Refit the resolved spectra with a shared, spatial or full nod response."""

import sys

import numpy as np
import pandas as pd

from rr_flat import standard
from rr_heads import combine
from rr_science import C,E,atmosphere,fit,resolution,test
from spring_slit import slit
from standard_nods import ORDERS


def response(archive,m,trace):
    j, = np.flatnonzero(ORDERS==m)
    with np.load("data/nods/"+archive.file.split(".")[0]+".npz") as z:
        assert str(z["sha"])==archive.sha256
        y = z["centers"][j,:,0]
        low,high = z["flux"][j,:,1].astype(float)
    # Retain the common A0V throughput. Only the difference in log response
    # across the slit varies. Its absolute level is fitted by the continuum.
    g = np.log(np.where(high>0.,high,np.nan))-np.log(np.where(low>0.,low,np.nan))
    g -= np.nanmedian(g[160:-160])
    dy = trace.separation/(y[1]-y[0])
    return g,dy


def run(name,prefix,m,labels,targets,inst,edge):
    log,data = slit("rrSlit",[m])
    w = data[m][:,0]
    sky = atmosphere(C*np.log(w.min())-10.,C*np.log(w.max())+10.)
    ids = pd.read_csv(E/"rrSlit_templates.csv").query("method=='coadd'").set_index("file")
    archive = pd.read_csv(E/"nod_archive.csv").set_index("visit")
    trace = pd.read_csv(E/"rrSlit_trace.csv").set_index(["order","file"])
    profile = pd.read_csv(E/inst)
    mask = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target,targets])
    library = [dict(np.load(f"data/{prefix}_{c}.npz")) for c in "AB"]
    fits,rows,samples = [],[],[]
    for r,s in zip(log.itertuples(),data[m]):
        i = r.Index//2
        if i not in archive.index:
            continue
        if m==92:
            row, = profile[(profile.civil==r.civil)&(profile.standard_id==r.standard_id)&
                           (profile.order==m)&(profile.part=="all")].itertuples()
            if not row.ok:
                print("Rejected standard fit",r.file,flush=True)
                continue
        c,rv,mix,star = combine(library,r,m,ids)
        assert (c=="A")==r.file.endswith(".high")
        g,dy = response(archive.loc[i],m,trace.loc[m,r.file.rsplit(".",1)[0]])
        R = resolution(profile,r,m)
        common = standard(s,profile,r,m,sky,R,0.,edge)
        modes = {k:z for k,z in star.items() if k in labels[1:] or k.startswith("blend_")}
        for action,scale in [("common",0.),("spatial",dy),("full",1.)]:
            spec = common.copy()
            if scale:
                factor = np.exp((.5-mix)*scale*g)
                spec[3] *= factor
                spec[4] *= factor**2
            key = dict(file=r.file,tag=action,order=m,component=c,civil=r.civil,
                       visit=i,fraction=scale,R=np.median(R))
            d = fit(spec,r.bvc,rv,sky,(star["grid"],star["flux"],modes),mask,R)
            fits.append(dict(**key,**d["info"]))
            for t in targets:
                prof,scores = test(d,key,t,labels[1:])
                samples.append(prof)
                rows.extend(scores)
        print(r.file,len(fits),flush=True)
    for label,d in [("fits",pd.DataFrame(fits)),("scores",pd.DataFrame(rows)),("profiles",pd.concat(samples))]:
        if label=="scores":
            d = d[d.cut==.85]
            if "scale" in d:
                d = d[d.scale.isna()|(d.scale==1)]
        d.to_csv(name+"_"+label+".csv",index=False,float_format="%.10g")


if __name__=="__main__":
    name,prefix,m,labels,targets,inst,*flags = sys.argv[1:]
    run(name,prefix,int(m),labels.split(","),list(map(float,targets.split(","))),inst,"edge" in flags)
