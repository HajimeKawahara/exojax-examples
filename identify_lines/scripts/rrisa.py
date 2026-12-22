"""Read public RRISA v3 IGRINS spectra with their standard-star extractions."""

from io import BytesIO
from pathlib import Path
import sys
import tarfile

import numpy as np
import pandas as pd
from astropy.io import fits

ORDERS = np.r_[72:95,99:122]
FIELDS = ["WAVELENGTH","SPEC_DIVIDE_A0V","SPEC_DIVIDE_A0V_VARIANCE","TGT_SPEC",
          "TGT_SPEC_VARIANCE","A0V_SPEC","A0V_SPEC_VARIANCE","VEGA_SPEC","SPEC_DIVIDE_CONT"]


def read(path,entry):
    stem = entry.FILENAME[:-5]
    spectra = {}
    with tarfile.open(path,"r:gz") as archive:
        for file in archive:
            if not file.name.endswith(".spec_a0v.fits"):
                continue
            assert file.isfile() and file.size<20_000_000
            band = file.name[3]
            assert file.name==stem.replace("SDCH","SDC"+band)+".spec_a0v.fits"
            start = {"K":71,"H":98}[band]
            with fits.open(BytesIO(archive.extractfile(file).read())) as h:
                h.verify("exception")
                head = h[0].header
                a = h["A0V_SPEC"].header
                assert head["OBSID"]==entry.FILENUMBER
                assert abs(head["JD-OBS"]-entry.JD)<.05
                assert head["OBSERVAT"]=="Gemini Observatory"
                hdr = (head["OBJECT"],a["OBJECT"],a["OBSID"],head["DATE-OBS"])
                for j,w in enumerate(h["WAVELENGTH"].data):
                    m = start+j
                    if m not in ORDERS:
                        continue
                    assert np.all(np.diff(w)>0) and len(w)==2048 and m not in spectra
                    values = np.array([h[name].data[j] for name in FIELDS])
                    _,f,_,y,_,s,_,v,_ = values
                    q = np.isfinite(f+y+s+v)&(y>0)&(s>0)&(v>0)
                    assert q.sum()>100
                    np.testing.assert_allclose(f[q]*s[q],y[q]*v[q],rtol=2.e-6)
                    spectra[m] = values
    return hdr,np.stack([spectra[m] for m in ORDERS])


if __name__=="__main__":
    tag,pattern = sys.argv[1:]
    log = pd.read_csv("data/rrisa.csv",low_memory=False)
    assert len(ORDERS)==46
    native = np.load("data/native.npz")
    params,data = [],[]
    for path in sorted(Path("data/rrisa").glob(pattern)):
        entry = log[log.FILENAME==path.name.split(".")[0]+".fits"].squeeze()
        assert "Luhman 16" in entry.NAME
        (obj,std,num,date),spec = read(path,entry)
        index = np.argmin(abs(native["bvc"]-entry.BVC))
        offset = abs(native["bvc"][index]-entry.BVC)
        match = offset<.001 and abs(native["day"][index]-entry.JD)<1
        row = dict(file=path.name,program=entry.PROGID,object=obj,civil=entry.CIVIL,utc=date,
                   bvc=entry.BVC,jd=entry.JD,standard=std,standard_id=num,listed=entry.STANDARD,
                   snh=entry.SNRH_pix,snk=entry.SNRK_pix,atlas_index=index if match else -1,
                   url=entry.FILE_URL)
        if entry.CIVIL>=20200000:
            assert not match
        print(row["file"],obj,std,num,entry.STANDARD,flush=True)
        params.append(row)
        data.append(spec)
    assert params
    pd.DataFrame(params).to_csv(tag+"_archive.csv",index=False,float_format="%.12g")
    np.savez_compressed(tag+".npz",orders=ORDERS,fields=FIELDS,spectra=data)
