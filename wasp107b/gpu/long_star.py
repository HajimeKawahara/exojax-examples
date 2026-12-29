"""Acquire the STScI solar-metallicity Phoenix library for a MIRI spot stress test."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess

from astropy.io import fits
import numpy as np

URL = "https://ssb.stsci.edu/trds/grid/phoenix/phoenixm00/phoenixm00_{}.fits"


def get(t):
    link = URL.format(t)
    f = subprocess.check_output(["curl","-fsSL","--max-time","45","--retry","2",link])
    with fits.open(BytesIO(f)) as file:
        v = file[1].data
        print(t,len(f),v.names,flush=True)
        w = v["WAVELENGTH"].astype(float)/1.e4
        good = (w>=4.5)&(w<=13.2)
        w,a = w[good],v["g45"].astype(float)[good]
        assert np.all(np.diff(w)>0.) and w.min()<5. and w.max()>12.
        assert np.all(a>0.)
    return t,w,a*w**2,dict(url=link,sha256=hashlib.sha256(f).hexdigest(),size=len(f))


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    tables,links = {},{}
    with ThreadPoolExecutor(4) as pool:
        for t,w,v,record in pool.map(get,[4400,4000,3400,3000]):
            links[t] = record
            tables["w"+str(t)],tables["f"+str(t)] = w,v
            print(t,len(w),np.median(w[:-1]/np.diff(w)),flush=True)
    np.savez(out.with_name("light.npz"),**tables)
    out.with_name("sources.json").write_text(json.dumps(links,indent=2))
    out.write_text(json.dumps(dict(summary="STScI PHOENIX mid-IR spectra at log g 4.5. Relative photon flux per log wavelength for an independent spot sensitivity check.",
                        metrics=dict(temperatures=dict(value=len(links),unit="models")))))
