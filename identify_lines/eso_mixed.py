"""Evaluate the unresolved CRIRES+ products under a grid of flux mixtures."""

from pathlib import Path
import sys

from astropy.io import fits
import numpy as np
import pandas as pd

from eso import exposure
from rr_science import C,atmosphere,fit,test


def product(suffix,chip):
    path, = Path("data").glob(f"ADP*{suffix}.fits")
    p = exposure(path)
    assert p["science"]
    key = divmod(chip,10)
    x,f = p["chips"][key]
    rec = fits.getdata(path,1)[0]
    select = (rec["ORDER"]==key[0])&(rec["DETEC"]==key[1])
    y = rec["FLUX"][select].astype(float)
    scale = np.nanmedian(y[np.isfinite(f)])
    np.testing.assert_allclose(y[np.isfinite(f)]/scale,f[np.isfinite(f)])
    return p["night"],p["bvc"],p["power"],(np.exp(x/C),None,None,f,(rec["ERR"][select]/scale)**2)


def mixture(a,b,weight):
    # Adopt a 3 km/s velocity separation from the resolved sequence.
    x = a["grid"]
    def red(k):
        return np.interp(x-3.,b["grid"],b[k])
    def mix(k):
        return weight*a[k]+(1.-weight)*red(k)
    modes = {k:mix(k) for k in a if k not in ("grid","flux") and not k.startswith("blend_")}
    for c,star in enumerate((a,b)):
        for k,v in star.items():
            if k.startswith("blend_"):
                modes[k+str(c)] = (1.-weight)*red(k) if c else weight*v
    return x-3.*(1.-weight),mix("flux"),modes


def spectra(chip,early):
    if early:
        mjd,bvc,R,ref = product("289",chip)
        log = pd.read_csv("mceg/evidence/early_slit.csv")
        with np.load("data/early_slit.npz") as z:
            for r in log[log.chip==chip].itertuples():
                f,err = z[r.key]
                yield mjd,bvc,R,(*ref[:3],f,err**2),dict(frame=r.frame,side=r.side,nod=r.nod)
    else:
        for suffix in ("289","001"):
            yield *product(suffix,chip),{}


def run(name,library,chip,targets,labels,early=False):
    a,b = [dict(np.load(f"data/{library}_{c}.npz")) for c in "AB"]
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target,targets])
    controls,rows,samples = [],[],[]
    models = {w:mixture(a,b,w) for w in (0.,.25,.5,.75,1.)}
    sky = None
    for mjd,bvc,R,spec,extra in spectra(chip,early):
        if sky is None or not early:
            sky = atmosphere(C*np.log(spec[0][0])-30.,C*np.log(spec[0][-1])+30.)
        powers = (R,70000,100000) if mjd==59945 else (R,60000,75000)
        for power in powers if extra.get("side","sum")=="sum" else (R,):
            cases = []
            for mix,model in models.items():
                d = fit(spec,bvc,20.-3.*mix,sky,model,guard,power)
                key = dict(mjd=mjd,chip=chip,R=power,nominal=power==R,mix=mix,**extra)
                if "mix" in labels:
                    key["fraction_A"] = key.pop("mix")
                # Select on the control pixels only. Record the full grid.
                cost = np.nanmean(np.minimum(abs(d["resid"][d["train"]]),.08)**2)
                controls.append(dict(**key,cost=cost,**d["info"]))
                cases.append((cost,key,d))
            best = min(z[0] for z in cases)
            for cost,key,d in cases:
                for t in targets:
                    assert not (d["train"]&(abs(d["x"]-C*np.log(t))<60.)).any()
                    prof,scores = test(d,dict(**key,selected=cost==best),t,labels)
                    if cost==best:
                        samples.append(prof)
                    rows.extend(scores)
            print(mjd,power,best,flush=True)
    for k,v in [("fits",pd.DataFrame(controls)),("scores",pd.DataFrame(rows)),("profiles",pd.concat(samples))]:
        v.to_csv(name+"_"+k+".csv",index=False,float_format="%.10g")


if __name__=="__main__":
    n,lib,chip,sites,keys,*flags = sys.argv[1:]
    run(n,lib,int(chip),list(map(float,sites.split(","))),keys.split(","),"--early" in flags)
