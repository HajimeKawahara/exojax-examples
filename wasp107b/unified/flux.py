"""PHOENIX fluxes on the full science range for stellar contrast tests."""
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess

from astropy.io import fits
import numpy as np
from long_star import URL


def run():
    out = Path(os.environ["MCEG_RESULT"])
    prior = json.loads(Path("work/gpu/longStar/sources.json").read_text())
    values, records = {}, {}
    for temp in [3000,3400,3800,4000,4200,4400,4800,5000]:
        link = URL.format(temp)
        f = subprocess.check_output(["curl","-fsSL","--max-time","100","--retry","2",link])
        digest = sha256(f).hexdigest()
        if str(temp) in prior:
            assert digest == prior[str(temp)]["sha256"]
        with fits.open(BytesIO(f)) as file:
            v = file[1].data
            w = v["WAVELENGTH"].astype(float)/1.e4
            use = (w >= .75) & (w <= 16.)
            w,a = w[use],v["g45"].astype(float)[use]
            assert (np.diff(w)>0).all() and w.min()<.81 and w.max()>14. and (a>0.).all()
        records[temp] = dict(url=link,sha256=digest,size=len(f))
        values["w"+str(temp)],values["f"+str(temp)] = w,a*w*w
        print(temp,len(w),w.min(),w.max(),flush=True)
    np.savez(out.with_name("light.npz"),**values)
    out.with_name("sources.json").write_text(json.dumps(records,indent=2))
    out.write_text(json.dumps(dict(summary="Extended STScI PHOENIX solar-composition g=4.5 model spectra only.",
                     metrics=dict(temperatures=dict(value=len(records),unit="models")))))


if __name__ == "__main__":
    run()
