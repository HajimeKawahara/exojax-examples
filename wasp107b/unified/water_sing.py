"""Repeat the four-transit water comparison at common G395H wavelengths."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from orthramp import factorize
from scipy.special import logsumexp

from band_forecast import visit
from marginal import spots
from odds_table import read, U
from paired import columns
from passbands import layout, spec
from solve import activity, contamination
from two_ends import cases


def forecast(y,ix,v,nodes):
    f,w = spots(nodes)
    c = activity(3400)[1][ix,None]
    colors = (1.-np.minimum(f,0.)*c)/(1.+np.maximum(f,0.)*c)
    wave = layout()[1][ix]
    x = v.observe(np.c_[np.ones(len(wave)),wave,wave>3.77,(wave>3.77)*wave])
    op = factorize(x,cholesky=v.L)
    def score(r):
        return logsumexp(w-.5*np.einsum("ij,ij->j",r,r))

    result = []
    for a in y:
        r = v.data[:,None]-v.observe(a[ix,None]*colors)
        result.append([score(v.white(r)),score(np.asarray(op.apply(r)))])
    z = np.array(result)
    np.testing.assert_allclose(z[:,0],visit(y,ix,v,order=nodes)[0],rtol=0.,atol=1.e-6)
    z[:,0] -= .5*(v.logdet+len(v.data)*np.log(2.*np.pi))
    return z


def run(source,old):
    dest = Path(os.environ["MCEG_RESULT"])
    table = read(old,"g395h")["rows"]
    with np.load(U/source/"fits.npz") as data:
        y = np.stack([data[k.split("/")[1]+"_y"]/contamination(np.array(r["p"]),3400)
                      for k,r in table.items()])
    assert all(k.startswith(source+"/") for k in table)
    assert len(y)=={"uFourWater":28,"uLeaveG395H":25,"uCarbonHold":35}[source]
    views = list(columns())+[(k,layout()[0]["Sing"],v) for k,v in cases()]
    if source in ("uLeaveG395H","uCarbonHold"):
        views.append(("native",layout()[0]["G395H"],spec("native")))
    out,errors = {},{}
    for key,ix,v in views:
        a,b = (forecast(y,ix,v,n) for n in (192,384))
        errors[key] = abs(a-b).max(0).tolist()
        np.testing.assert_allclose(a,b,atol=1.e-6,rtol=0.)
        for code,mode in (("EEE","means"),("full","sing"),("native","native")):
            if key==code:
                np.testing.assert_allclose(b[:,0],[r[mode] for r in table.values()],
                                           atol=1.e-6,rtol=0.)
        out[key] = b
        print(key,errors[key],flush=True)
    for first,second in (("SSS","center"),("full","both")):
        np.testing.assert_allclose(out[first],out[second],atol=1.e-6,rtol=0.)
    dest.with_name("water.json").write_text(json.dumps(dict(
        keys=list(table),errors=errors,scores={k:z.tolist() for k,z in out.items()})))
    dest.write_text(json.dumps(dict(summary="Held-out G395H predictions. Columns contain stellar marginal log density and continuum-projected log kernel.")))


if __name__=="__main__":
    run(*sys.argv[1:])
