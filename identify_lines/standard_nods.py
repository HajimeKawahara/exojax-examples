"""Keep compact, separate nod spectra from the RRISA standards tied to 2018 visits."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import subprocess
import sys
import tarfile

from astropy.io import fits
import numpy as np
import pandas as pd

ORDERS = np.r_[72:95,99:122]


def standards():
    data = pd.read_csv("data/reduced_log.csv",low_memory=False).set_index("FILENAME")
    log = pd.read_csv("mceg/evidence/rrSpring_archive.csv")
    for r in log.query("atlas_index>=0").itertuples():
        name = f"SDCH_{r.civil}_{r.standard_id:04d}"
        row = data.loc[name+".fits"]
        assert row.OBJNAME_super==r.standard and row.FACILITY=="Gemini South"
        assert re.fullmatch(r"https://utexas\.box\.com/shared/static/[a-z0-9]+\.gz",row.FILE_URL)
        yield r,name,row.FILE_URL


def nods(d):
    # Determine both apertures from the interior of this order.
    p = np.nanmedian(d[:,200:1800],axis=1)
    loc = [np.nanargmax(abs(p[10:42]))+10,np.nanargmax(abs(p[58:90]))+58]
    sign = np.sign(p[loc])
    assert sign.prod()<0
    for y,s in zip(loc,sign):
        out = []
        for w in (3,6,10):
            a = d[y-w:y+w+1]*s
            keep = np.isfinite(a)
            q = abs(p[y-w:y+w+1])[:,None]
            # Correct missing pixels using the spatial template.
            weight = np.sum(q*keep,axis=0)/q.sum()
            out.append(np.nansum(a,axis=0)/np.where(weight>.8,weight,np.nan))
        yield [y,s],out


def extract(raw,name,r):
    result = {}
    with tarfile.open(fileobj=BytesIO(raw),mode="r:gz") as archive:
        for f in archive:
            if not f.name.endswith((".spec.fits",".spec2d.fits")):
                continue
            band = f.name[3]
            assert f.isfile() and f.size<50_000_000
            assert f.name.startswith(name.replace("SDCH","SDC"+band)+".")
            with fits.open(BytesIO(archive.extractfile(f).read())) as h:
                a = h[0].header
                start = {"H":98,"K":71}[band]
                if f.name.endswith(".spec.fits"):
                    # The 2D file can carry the sky wavelength reference header.
                    assert a["OBSID"]==r.standard_id and a["OBJECT"]==r.standard
                    for j,w in enumerate(h[1].data):
                        result[j+start] = [w.copy(),h[0].data[j].copy()]
                else:
                    for j,d in enumerate(h[0].data):
                        if j+start in ORDERS:
                            result[j+start].extend(zip(*nods(d)))
            if all(m in result and len(result[m])==4 for m in ORDERS):
                break
    w,y,centers,flux = map(np.asarray,zip(*(result[m] for m in ORDERS)))
    assert flux.shape==(len(ORDERS),2,3,2048)
    assert np.all(np.diff(w,axis=1)>0.)
    both = flux[:,:,1].sum(1)
    keep = np.isfinite(both+y)
    assert np.corrcoef(y[keep],both[keep])[0,1]>.9
    return dict(wave=w,combined=y,centers=centers,flux=flux.astype("f4"))


def fetch(use):
    dest = Path("data/nods")
    dest.mkdir(exist_ok=True)
    for r,name,url in standards():
        if use and str(r.Index) not in use:
            continue
        out = dest/(name+".npz")
        if out.exists():
            continue
        local = Path("data/rrisa")/(name+".tar.gz")
        if local.is_file():
            raw = local.read_bytes()
        else:
            raw = subprocess.check_output(["curl","-L","--proto","=https","--fail","--silent",
                     "--show-error","--retry","2","--max-time","180",url])
        print(r.Index,name,len(raw),flush=True)
        data = extract(raw,name,r)
        with out.open("xb") as f:
            np.savez_compressed(f,orders=ORDERS,sha=sha256(raw).hexdigest(),size=len(raw),url=url,
                                **data)


if __name__=="__main__":
    fetch(sys.argv[1:])
