"""Measure narrow structure in extracted samples before stellar resampling."""

from zipfile import ZipFile
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from epochs import exposures
from profiles import fwhm


def sample_stats(x, err):
    valid = np.isfinite(x+err)&(err>0)&(err<.25)
    x = np.where(valid,x,np.nan)
    # Contrast with immediate neighbors. An unresolved line is spread over ~6 samples.
    contrast = -.5*np.diff(x,n=2,axis=1,prepend=np.nan,append=np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        return pd.DataFrame(dict(pixel=np.arange(x.shape[1]),n=np.isfinite(contrast).sum(axis=0),
                flux=np.nanmedian(x,axis=0),contrast=np.nanmedian(contrast,axis=0),
                above=(x>1.5).sum(axis=0),spike=(contrast>.25).sum(axis=0)))


def compare(frames):
    profiles = []
    fig,axes = plt.subplots(2,2,figsize=(9,6),sharey=True,layout="constrained")
    for i,c in enumerate("AB"):
        v,y,pixel = (frames[f"{c}79_2.25475_{k}"] for k in ("v","residual","pixel"))
        dv = np.median(np.diff(v))
        width = fwhm(2.25475)/dv
        for half in (6,12):
            for lo,hi in ((0,0),(1173,1176),(1169,1178)):
                use = (abs(v)<half)&np.isfinite(y)&((pixel<lo)|(pixel>hi))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore",RuntimeWarning)
                    night = [np.nanmedian(y[use&(frames["day"][:,None]==n)])
                             for n in np.unique(frames["day"])]
                    a = np.array(night)
                    profiles.append(dict(component=c,half=half,lo=lo,hi=hi,
                       resolution_pixels=width,points=use.sum(),epochs=use.any(axis=1).sum(),
                       nights=np.isfinite(a).sum(),positive=(a>0).sum(),median=np.nanmedian(a)))
        idx = np.argsort(frames["bvc"])
        vplot = np.linspace(-35,35,141)
        stellar = np.array([np.interp(vplot,x,z) for x,z in zip(v,y)])
        for ax,values,x,clip in zip(axes[i],(y,stellar),(pixel[0],vplot),(.14,.14) if i==0 else (2.,2.)):
            im = ax.pcolormesh(x,np.arange(len(idx)),values[idx],vmin=-clip,vmax=clip,
                               shading="nearest",cmap="RdBu_r",rasterized=True)
            ax.set_yticks([0,46,92],np.round(frames["bvc"][idx[[0,46,92]]],1))
        axes[i,0].set_xlim(1156,1191)
        axes[i,0].set_ylabel(f"{c}    BVC (km/s)")
        axes[i,1].axvline(0,c=".3",lw=.7,ls=":")
        fig.colorbar(im,ax=axes[i],label="Flux residual")
    axes[0,0].set_title("Extracted sample")
    axes[0,1].set_title("Stellar rest frame")
    axes[1,0].set_xlabel("Sample index (zero based)")
    axes[1,1].set_xlabel("Velocity from 2.25475 µm (km/s)")
    fig.suptitle("Luhman 16    /    IGRINS order 79    /    93 exposures per component")
    fig.savefig("samples79.png",dpi=180)
    fig.savefig("samples79.pdf")
    return pd.DataFrame(profiles)


if __name__=="__main__":
    rows = []
    frames = np.load("data/native.npz")
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        for m in [*range(72,95),*range(99,122)]:
            f,bvc,day = exposures(archive,m)
            np.testing.assert_equal(bvc,frames["bvc"])
            for c,col in (("A",1),("B",3)):
                tab = sample_stats(f[:,:,col],f[:,:,col+1])
                tab = tab[tab.n>=47].copy()
                tab["rank"] = tab.contrast.abs().rank(ascending=False)
                rows.append(tab.assign(component=c,order=m))
    d = pd.concat(rows)
    d["global_rank"] = d.contrast.abs().rank(ascending=False)
    keep = (d["rank"]<=3)|((d.pixel>=1167)&(d.pixel<=1180))|(d.spike>=47)
    d[keep].to_csv("sharp_pixels.csv",index=False,float_format="%.9g")
    compare(frames).to_csv("samples79.csv",index=False,float_format="%.8g")
    print(len(d), (d.spike>=47).sum())
