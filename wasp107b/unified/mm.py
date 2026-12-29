"""Local methane substitution in the five-transit fits using the existing MM data."""
import gc
import json
import os
from pathlib import Path
import sys

from hapi import abundance
import jax.numpy as jnp
import numpy as np

from detail import conditional, layout, U
from errors import selected
from grid import teacher
from marginal import Atmosphere
from orthogonal import clean
from planet import manifest, read_op
from solve import best, contamination


def run(*items):
    out = Path(os.environ["MCEG_RESULT"])
    atm = Atmosphere(limit=1)
    groups,waves = layout()
    obs,op = conditional()
    g = groups["G395H"][obs.mask]
    weights = clean(obs,op)[1]
    art = atm.engine.arts[0]
    nu = np.asarray(art.nu_grid)
    a,b = np.searchsorted(nu,[2900.0001,3199.9999])
    b -= (b-a)%2
    valid = np.zeros_like(waves,dtype=bool)
    for ix,start,w in read_op(manifest("uIP","ip"),"mid"):
        valid[np.asarray(ix)] = (np.asarray(start)>=a)&(np.asarray(start)+w.shape[1]<=b)
    ranges = {}
    for instrument in ("G395H","F322W2"):
        ix = groups[instrument]
        w = waves[ix][valid[ix]]
        ranges[instrument] = [len(w),w.min(),w.max()]
    print("valid",ranges,flush=True)
    points = {}
    for item in items:
        law,src,tags = item.split("/")
        for tag in tags.split(","):
            s = best(src,"noise"+law+"-full"+tag)
            assert s.p[12]==0 and s.p[20]<-20
            points[src+"/"+law+"/"+tag] = s
    with np.load("work/gpu/dbCH4/mdb.npz") as file:
        np.testing.assert_array_equal(file["uniqiso"],[1])
    opa = teacher("MM",nu[a:b])
    replacement = {}
    for t in sorted(set(s.p[1] for s in points.values())):
        xs = opa.xsmatrix(jnp.full_like(art.pressure,t),art.pressure)
        replacement[t] = np.asarray(xs)
        assert xs.shape==(48,b-a) and np.isfinite(replacement[t]).all()
        print(t,xs.shape,flush=True)
    del opa,xs
    gc.collect()
    result = {}
    for key,s in sorted(points.items(),key=lambda x:x[1].p[1]):
        p,t = s.p,s.p[1]
        full = selected(key.split("/")[1]+"-full")
        tables,lines,mass = atm.load(t)
        star = np.asarray(contamination(p,3400))
        base = np.asarray(atm(p))*star
        np.testing.assert_allclose(base,s.y,atol=1.e-5,rtol=0.)
        trace = lines,jnp.full((1,len(art.pressure)),10.**p[22]),mass
        r = full.residual(base)
        z = weights@(obs.data-base[g])
        tests = {}
        mid = tables[0]
        for use in (float(abundance(6,1)),1.):
            alt = mid[3].at[:,a:b].set(jnp.asarray(use*replacement[t],dtype=mid[3].dtype))
            grids = (mid[:3]+(alt,)+mid[4:],)+tables[1:]
            y = np.asarray(atm.engine.model(p[:15],atm.profile,grids,trace))*star
            shift = np.where(valid,y-base,0.)
            if p[6]<-20.:
                assert max(abs(shift))<1.e-6
            v = shift[g]
            norms = [np.linalg.norm(c@v) for c in (op.bin_operator,op.T)]
            np.testing.assert_allclose(np.linalg.norm(norms),np.linalg.norm(obs.white(v)),atol=1.e-8)
            dz = -weights@v
            assert max(abs(dz[:11]))<=norms[1]+1.e-8
            after = full.residual(base+shift)
            change = after**2-r**2
            per_band = {k:change[ix].sum() for k,ix in full.rows.items()}
            np.testing.assert_allclose(sum(per_band.values()),change.sum(),atol=1.e-8)
            tests[use] = dict(peak={k:max(abs(shift[groups[k]])) for k in ranges},
                means=norms[0],detail=norms[1],dq=change.sum(),parts=per_band,
                methane=z[3],shift=dz[3],isolated=dz[9],max_line=max(abs(dz[:11])))
        result[key] = tests
        print(key,tests[use]["shift"],flush=True)
        del tables,mid,grids,alt,lines,trace
    out.with_name("lists.json").write_text(json.dumps(dict(coverage=ranges,changes=result),
                                                      default=float,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Substitution of MM for HITEMP 2020 on shared G395H and camera coverage. Atmosphere, bulk mass and other wavelengths held fixed.")))


if __name__=="__main__":
    run(*sys.argv[1:])
