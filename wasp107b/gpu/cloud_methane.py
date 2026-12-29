"""Exchange cloud opacity and geometry separately at fixed transported chemistry."""
import json
import os
from pathlib import Path

import jax
import numpy as np

from forecast import read
from isotopes import load_iso
from observations import inputs, total
from predictive import directions
from training import cloud_pressure


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    v,labels,zero = directions(g,total(g,"correlated"))
    i = list(labels).index("means_noCH4")
    art,grid,_,predict = load_iso()
    call = jax.jit(predict)
    p = read("methaneTransfer/states.npz")
    y = read("methaneTransfer/spectra.npz")
    f = read("isoMeans/fits.npz")
    rows = {}
    for case in ("means","native","public"):
        for suffix in ("","_methane"):
            for a,b in (("ATMO","NEMESIS"),("NEMESIS","ATMO")):
                name = case+"_"+a+suffix
                other = p[case+"_"+b+suffix]
                for tag,ix in dict(original=[],cloud=[2],geometry=[0,10,11],both=[0,2,10,11]).items():
                    q = p[name].copy()
                    q[ix] = other[ix]
                    on,off = [np.asarray(call(q,f[k+"_f"])) for k in ("uniform","noCH4")]
                    if not ix:
                        np.testing.assert_allclose(on,y[name],atol=1.e-6,rtol=0.)
                    rows[name+"_"+tag] = dict(unit_bar=cloud_pressure(art,grid,q),
                        contrast=v[i]@on-zero[i],methane=v[i]@(on-off))
    out.with_name("cloud.json").write_text(json.dumps(rows,indent=2))
    out.write_text(json.dumps(dict(summary="Paired cloud and geometry substitutions on the same methane contrast. Fixed states only.",
        metrics={k:dict(value=r["methane"],unit="noise standard deviations") for k,r in rows.items() if k.startswith("means_")})))
