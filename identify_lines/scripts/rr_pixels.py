"""Check the order 79 spikes against rectified spatial data from the same nights."""

from io import BytesIO
from pathlib import Path
import tarfile
import warnings

from astropy.io import fits
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = Path("mceg/evidence")
PIX = np.arange(1140,1210)


def read(file):
    with tarfile.open("data/rrisa/"+file) as archive:
        for f in archive:
            if f.name.startswith("SDCK") and f.name.endswith(".spec2d.fits"):
                assert f.isfile() and f.size<50_000_000
                return fits.getdata(BytesIO(archive.extractfile(f).read()))[1:24]


def scaled(a):
    control = (PIX<1166)|(PIX>1182)
    return a/np.nanmedian(a[...,control],axis=-1,keepdims=True)


def apertures(z,model):
    # Estimate the two peak positions on sidebands. These apertures may
    # contain light from both components. Their names describe spatial rows.
    p = np.nanmedian(z[:,1000:1130],axis=1)
    p = np.nan_to_num(p)
    pair = p[:-18]+p[18:]
    low = np.argmax(pair[14:66])+14
    raw = z[:,PIX]
    data = raw-np.nanmedian(raw,axis=0)
    _,flux,_,target,_,std,_,vega,_ = model[:,PIX]
    out = dict(merged=scaled(flux),target=scaled(target),standard=scaled(std/vega))
    for label,k in [("low",low),("high",low+18)]:
        weights = p[k-3:k+4].clip(0.)[:,None]
        for suffix,array in [("",data),("_raw",raw)]:
            q = array[k-3:k+4]
            support = (np.isfinite(q)*weights).sum(0)/weights.sum()
            y = np.nansum(q,axis=0)/support.clip(.001)
            out[label+suffix] = scaled(np.where(support>.85,y*vega/std,np.nan))
    return low,out


def run():
    log = pd.read_csv(E/"rrSpring_archive.csv")
    table = pd.read_csv("data/reduced_log.csv",low_memory=False).set_index("FILENAME")
    data = np.load("data/rrSpring.npz")
    m, = np.flatnonzero(data["orders"]==79)
    raw = np.load("data/native.npz")
    links = pd.read_csv(E/"standard_links.csv").set_index("file")
    profiles,bad,counts = [],[],[]
    for row,model in zip(log.itertuples(),data["spectra"][:,m]):
        name = row.file.split(".")[0]+".fits"
        block = table.loc[name]
        ids = [f"SDCH_{row.civil}_{int(i):04d}.fits" for i in block.FILES.split() if i!="999"]
        idx = links.loc[links.index.intersection(ids),"index"].values
        if not len(idx):
            continue
        a = read(row.file)
        counts.append((~np.isfinite(a)).sum(axis=1))
        z = a[79-72]
        bad.append(~np.isfinite(z[:,PIX]))
        center,out = apertures(z,model)
        for c in "AB":
            key = c+"79_2.25475_"
            col = np.searchsorted(raw[key+"pixel"][0],PIX)
            np.testing.assert_equal(raw[key+"pixel"][0,col],PIX)
            out[c] = np.nanmedian(scaled(raw[key+"flux"][idx][:,col]),axis=0)
        profiles.append(pd.DataFrame(dict(file=row.file,native=len(idx),pixel=PIX,
                                  missing=counts[-1][7,PIX],lower=center,**out)))
    d = pd.concat(profiles)
    missing = np.array(counts)
    assert missing.shape==(len(profiles),23,2048)
    orders,pixels = np.meshgrid(np.arange(72,95),np.arange(2048),indexing="ij")
    x = pd.DataFrame(dict(order=orders.ravel(),pixel=pixels.ravel(),mean=missing.mean(0).ravel(),
                          median=np.median(missing,0).ravel(),n15=(missing>=15).sum(0).ravel()))
    x = x[x.pixel.between(30,2017)].copy()
    x["rank"] = x["mean"].rank(ascending=False,method="min")
    x["within"] = x.groupby("order")["mean"].rank(ascending=False,method="min")
    x[(x["rank"]<=50)|(x.order.eq(79)&x.pixel.between(1165,1183))].to_csv(
        "rr_columns.csv",index=False,float_format="%.8g")
    d.to_csv("rr_apertures.csv",index=False,float_format="%.8g")
    print(len(profiles),d.groupby("file").native.first().sum(),len(x))
    print(d[d.pixel.isin([1173,1176])].groupby("pixel").median(numeric_only=True).round(3))
    return d,np.mean(bad,axis=0)


def plot(d,mask):
    x = d.groupby("pixel").median(numeric_only=True)
    fig,axes = plt.subplots(4,1,figsize=(9,8.8),sharex=True,gridspec_kw={"height_ratios":[1.3,1,1,1]})
    fig.subplots_adjust(left=.1,bottom=.125,right=.773,top=.88,hspace=.18)
    fig.text(.11,.949,"A check on the 2.25475 µm residual",fontsize=16,weight="bold",color="#203a54")
    fig.text(.11,.913,"IGRINS order 79    /    The same 2018 exposures in two reductions",fontsize=10)
    axes[0].imshow(mask,extent=(PIX[0]-.5,PIX[-1]+.5,-.5,99.5),origin="lower",aspect="auto",
                   cmap="magma_r",vmin=0,vmax=1,interpolation="nearest")
    fig.colorbar(axes[0].images[0],cax=fig.add_axes([.8,.733,.016,.137]),label="Fraction missing")
    axes[0].set_ylabel("Spatial row")
    for i,(names,labels) in enumerate([(("A","B"),("Atlas inputs A","Atlas inputs B")),
                                  (("low_raw","high_raw","merged"),("Lower aperture","Upper aperture","RRISA AB")),
                                  (("low","high","merged"),("Lower − median","Upper − median","RRISA AB"))],1):
        ax = axes[i]
        for k,label,color in zip(names,labels,["#1b6385","#c45624","#1a805e"]):
            ax.plot(x.index,x[k],label=label,color=color,lw=1.5,marker=".",ms=4)
        ax.axhline(1,color="grey",lw=.5)
        ax.set_ylabel("Relative flux")
        ax.legend(loc="center left",bbox_to_anchor=(1.,.5),frameon=False,fontsize=9)
        ax.spines[["right","top"]].set_visible(False)
    for ax in axes:
        ax.axvspan(1169.5,1177.5,fc="#c7782a",alpha=.11)
        ax.set_xlim(1142,1207)
    axes[-1].set_xlabel("Sample index in the extracted order (zero based)")
    fig.text(.1,.036,"Profiles show medians over 21 groups, each scaled on sidebands. The spatial apertures can mix A and B.\nThe last panel subtracts each column’s spatial median before summing the same seven rows.",fontsize=9)
    for ext in ["pdf","png"]:
        fig.savefig("rr_apertures."+ext,dpi=175,**({"metadata":{"CreationDate":None}} if ext=="pdf" else {}))


if __name__=="__main__":
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore","All-NaN slice encountered")
        plot(*run())
