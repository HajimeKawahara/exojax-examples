"""Test fixed line predictions on lower-resolution ESO X-shooter spectra."""

from pathlib import Path
import sys

from astropy.io import fits
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from exojax.database.core_atom.io import air_to_vac
from rr_science import C,DX,atmosphere,fit,orthramp_gaussian

# Each group uses one stellar synthesis. The two sources are unresolved here.
SITES = {
    "methLocal110":([1.62739],"HITEMP no_ch4 no_h2s no_nh3 no_feh alternative"),
    "gasLocal106":([1.69776],"w24 alternative no_ch4 no_h2s"),
    "methLocal103":([1.73535,1.742305],"w24 alternative no_ch4 no_h2s"),
    "methLocal102":([1.75665,1.75064],"virtual alternative reverse no_ch4 no_nh3"),
    "local100":([1.78081,1.78675],"spin w24 no_ch4 no_h2s"),
    "gradWidths":([1.98139],"no_seven width_seven no_h2s no_nh3 no_ch4"),
    "gasLocal87":([2.05458,2.0574958],"spin virtual no_ch4 no_nh3"),
    "gasLocal85":([2.08420,2.08698,2.09493],"u116964 u198288 u203869 no_ch4"),
    "kLab83":([2.14736],"no_eight more_eight no_highj no_ch4 no_nh3"),
    "labModel":([2.18466],"lab_pair lab_others position strength"),
    "kHot79":([2.24378,2.25475],"no_ch4 no_h2s no_nh3 HITEMP"),
    "condMM":([2.29338,2.29393,2.32248,2.32392,2.34201,2.34465],
              "switch mix mix_switch no_ch4 no_nh3"),
}


def read(path):
    with fits.open(path) as z:
        h = z[0].header
        assert h["SPECSYS"]=="TOPOCENT" and z[1].header["TUCD1"]=="em.wl;obs.atmos"
        assert z[1].header["TUNIT1"]=="nm" and h["ARCFILE"].replace(":","_")==path.name
        d = z[1].data[0]
        x = C*np.log(air_to_vac(d["WAVE"].astype(float)*10.)*1.e-4)
        assert np.all(np.diff(x)>0.)
        raw = np.where(d["QUAL"]==0,d["FLUX"],np.nan)
        return h,x,raw,d["ERR"].astype(float)**2


def score(f,t,labels,span):
    v = f["x"]-C*np.log(t)
    z,r,y = f["tr"],f["resid"],f["pred"]
    data = f["good"]&(abs(v)<span)
    g = np.column_stack([f["response"][k] for k in labels])
    for cut in (.65,.85):
        use = data&(z>=cut)
        if use.sum()<8 or not np.any(use&(abs(v)<span/3.)):
            continue
        w = f["white"](use)
        basis = np.column_stack([y,v*y/span,f["shift"]])
        basis,ctrl,d,model = [w(q) for q in (basis,f["control"],r,g)]
        def pad(q):
            return np.pad(q,[(0,64-use.sum()),(0,0)][:q.ndim])
        a = orthramp_gaussian(pad(d),pad(basis),pad(model),np.ones(64),gaussian_modes=pad(ctrl))
        core = use&(abs(v)<span/3.)
        for i,k in enumerate(labels):
            norm = float(a["q"][i])
            yield dict(target=t,cut=cut,pixels=use.sum(),central=core.sum(),proposal=k,q=norm,
                       obs=r[core].mean(),change=g[core,i].mean(),fixed=model[:,i]@(2*d-model[:,i]),
                       projected=2*float(a["score"][i])-norm)


def run(name,libs,mixes,scales):
    exposures = [read(p) for p in sorted(Path("data").glob("ADP.*.fits"))]
    assert exposures
    fits_out,scores = [],[]
    for lib in libs:
        sites,names = SITES[lib]
        labels = names.split()
        guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,sites,pd.read_csv("anchors.csv").target])
        a,b = [dict(np.load(f"data/{lib}_{c}.npz")) for c in "AB"]
        grid = a["grid"]
        sky = atmosphere(grid.min()-200.,grid.max()+200.)
        u,z = sky
        for h,x0,y0,var0 in exposures:
            # Cut at least one instrumental width away from the synthesis edges.
            keep = (x0>grid.min()+120.)&(x0<grid.max()-120.)
            x,y,var = x0[keep],y0[keep],var0[keep]
            bvc,rv = h["ESO QC VRAD BARYCOR"],19.
            train = np.isfinite(y+var)&(y>0.)&(var>0.)
            if train.mean()<.8:
                print("Sparse coverage",lib,h["ARCFILE"],train.mean(),flush=True)
                continue
            for t in guard:
                train &= abs(x+bvc-rv-C*np.log(t))>200.
            for mix in mixes:
                def combine(k):
                    return mix*a[k]+(1-mix)*np.interp(grid,b["grid"],b[k])
                star = combine("flux")
                modes = {k:combine(k) for k in labels}
                for scale in scales:
                    R = h["SPEC_RES"]*scale
                    model = np.interp(u+bvc-rv,grid,star)*np.exp(-z.sum(0))
                    blur = gaussian_filter1d(model,C/(2.35482*DX*R))
                    # Register once on control features, allowing a slit offset.
                    offsets = np.arange(-36.,37.,2.)
                    v = y[train]/gaussian_filter1d(y[train],24.)
                    pred = np.array([np.interp(x[train]+s,u,blur) for s in offsets])
                    rho = np.corrcoef(v,pred/gaussian_filter1d(pred,24.,axis=1))[0,1:]
                    shift = offsets[np.argmax(rho)]
                    spec = (np.exp((x+shift)/C),None,None,y,var)
                    f = fit(spec,bvc,rv,sky,(grid,star,modes),guard,np.full(3,R),degree=4,guard=165.)
                    key = dict(library=lib,file=h["ARCFILE"],mix=mix,R=R,offset=shift,bvc=bvc)
                    fits_out.append(dict(**key,**f["info"]))
                    for t in sites:
                        for item in score(f,t,labels,max(90.,2.*C/R)):
                            scores.append(dict(**key,**item))
                    print(lib,h["DATE-OBS"],mix,R,shift,round(f["info"]["mad"],5),flush=True)
    for k,rows in [("fits",fits_out),("scores",scores)]:
        pd.DataFrame(rows).to_csv(f"{name}_{k}.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    name,mixtures,widths,*libs = sys.argv[1:]
    run(name,libs,*[list(map(float,arg.split(","))) for arg in (mixtures,widths)])
