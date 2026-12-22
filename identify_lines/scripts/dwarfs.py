"""Register high-resolution H or K spectra with well constrained water and CO lines."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d

from catalog import BASE, CO, carbon_monoxide, partition, strengths, water
from check_atlas import C


def spectra(path):
    with fits.open(path) as h:
        obj = h[0].header["OBJECT"]
        if path.stem.startswith("J"):
            assert path.stem == obj+"_NIR"
            for i in range(45,56):
                x, y, e = [h[key].data[i] for key in ("WAVE","SPEC","SIG")]
                assert np.all(np.diff(x) > 0)
                yield i, C*(x-np.log(1.e4)), y, e, obj
        else:
            assert h[0].header["SPECSYS"] == "TOPOCENT"
            assert all(x.verify_checksum() == x.verify_datasum() == 1 for x in h)
            row = h[1].data[0]
            for i in range(0, len(row["WAVE"]), 2048):
                w,y,e,q = [row[k][i:i+2048] for k in ("WAVE","FLUX","ERR","QUAL")]
                assert np.all(np.diff(w)>0)
                yield i//2048,C*np.log(w/1000),np.where(q==0,y,np.nan),e,obj


def templates(kband=False):
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um, pd.read_csv("anchors.csv").target,
                              pd.read_csv("neighbors.csv").target])
    for base in (BASE, CO):
        if base == BASE:
            blocks = range(40,52) if kband else range(55,68)
            d = pd.concat([water(i,1.e-25) for i in blocks])
            d = d[(d.degree >= 8) & (d.error < .003) & (d.el > 1800.)].copy()
            d.nu += d.du-d.dl
        else:
            d = carbon_monoxide()
            d = d[d.nu.between(4000,5200) if kband else d.nu.between(5500,6800)]
        s = strengths(2600.,d.A.values,d.g.values,d.nu.values,d.el.values,partition(base))
        v = C*np.log(1e4/d.nu.values)
        use = s > (3.e-24 if base == BASE else 1.e-24)
        for t in centers:
            use &= abs(v-C*np.log(t)) > 400
        ids = np.argsort(v[use])
        yield v[use][ids], np.sqrt(s[use][ids]/1.e-23).clip(max=3.)


def register(path, lines):
    dv = np.arange(-150.,150.1,.25)
    curves = []
    for i, x, y, e, obj in spectra(path):
        ok = np.isfinite(y+e) & (y>0.) & (e>0.)
        if ok.sum() < 500:
            continue
        f = np.interp(x,x[ok],np.log(y[ok]))
        r = gaussian_filter1d(f,18)-f
        # Winsorize cosmic rays, atomic lines and uncorrected terrestrial lines.
        r = np.where(ok, r.clip(-.08,.08),0.)
        for species,(v,weight) in zip(("water","CO"),lines):
            use = (v>x[0]+151) & (v<x[-1]-151)
            if use.any():
                curves.append((i,species,weight[use] @ np.interp(v[use,None]+dv,x,r)))
    row = dict(filename=path.name,star=obj)
    for key, mask in [("water",lambda i,t:t=="water"),("CO",lambda i,t:t=="CO"),
                      ("odd",lambda i,t:i%2),("even",lambda i,t:not i%2),("rv",lambda i,t:True)]:
        curve = np.sum([v for i,t,v in curves if mask(i,t)],axis=0)
        row[key] = dv[np.argmax(curve)]
        row[key+"_contrast"] = (curve.max()-np.median(curve))/np.std(curve)
    return row


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv)>1 else "dwarfs"
    kband = name == "kDwarfs"
    lines = list(templates(kband))
    select = {"kDwarfs": ("K_ADP",), "otherDwarfs": ("P_ADP",),
              "moreDwarfs": ("M_ADP",)}.get(name, ("H_ADP","J"))
    paths = [p for p in sorted(Path("data").glob("*.fits")) if p.name.startswith(select)]
    d = pd.DataFrame([register(p,lines) for p in paths])
    d.to_csv(name+".csv",index=False,float_format="%.9g")
    print(d.round(2).to_string(index=False))
