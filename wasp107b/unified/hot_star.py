"""Read the PHOENIX high resolution library at the existing stellar temperatures."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from astropy.io import fits
import numpy as np

import sources
from response import TEMPS


def run():
    out = Path(os.environ["MCEG_RESULT"])
    base = sources.ROOT
    wave,ref,*_ = sources.requests_for("star")
    w = fits.getdata(base/wave.split("/")[-1]).astype(float)/1.e4
    take = (w>=2.54)&(w<=5.48)
    files = {str(t):ref.replace("04400",f"0{t}") for t in TEMPS}
    values = {}
    for t,uri in files.items():
        if (base/uri.split("/")[-1]).is_file():
            values[t] = sources.get(uri)
    sources.ROOT = out.parent
    todo = [t for t in files if t not in values]
    with ThreadPoolExecutor(3) as pool:
        values.update(zip(todo,pool.map(sources.get,[files[t] for t in todo]),strict=True))
    data = {}
    for t,r in values.items():
        assert "error" not in r,r
        f = fits.getdata(r["path"]).astype(float)
        assert f.shape==w.shape and np.all(f[take]>0)
        data["f"+t] = f[take]*w[take]**2
    np.savez_compressed(out.with_name("light.npz"),w=w[take],**data)
    out.with_name("sources.json").write_text(json.dumps(values,indent=2))
    out.write_text(json.dumps(dict(summary="PHOENIX stellar fluxes for G395H only, solar abundance and log g 4.5. All eight temperatures checked.")))


if __name__=="__main__":
    run()
