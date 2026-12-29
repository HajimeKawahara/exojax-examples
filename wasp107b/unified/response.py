"""Apply the published sampling, exposure smear and the standard ExoJAX IP."""
import json
import os
from pathlib import Path
import sys
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

from passbands import arrays, layout, U
from detector import response, sample
from grid import wavenumber_grid
from instruments import project
from opacity import BOUNDS
from other import stellar
from trial import digest

TEMPS = [3000,3400,3800,4000,4200,4400,4800,5000]


def operators(band,nu,flux):
    g,_,pub,a = arrays()
    groups,_ = layout()
    if band=="mid":
        yield "G395H",groups["G395H"],*response(nu,g)
        yield "Sing",groups["Sing"],*response(nu,g,public=(pub["wave"],pub["width"]),order=16)
    for key in ("F322W2","F444W","SOSS","MIRI","F322W2tshirt","F444Wtshirt","Eureka"):
        edges = a[key][0]
        w = edges.mean(0)
        long = key in ("MIRI","Eureka")
        use = np.where(w<2.81,"short",np.where(w<5.05,"mid","long"))==band
        if long:
            use[:] = band=="long"
        if not use.any():
            continue
        w,e = w[use],edges[:,use]
        if long:
            power = np.minimum(160.,40.+24.*(w-5.))
            star = flux["w4400"],flux["f4400"]
        else:
            power = np.full(len(w),700.) if key=="SOSS" else np.polyval([3.35,-41.9,95.5,536.,-240.],w)
            star = stellar(4400)
        order = max(40 if key.startswith("F") else 20,int(np.ceil(6.*max((e[1]-e[0])*power/w))))
        yield key,groups[key][use],*project(nu,None,e,power,order=order,illumination=star,smear=not long)


def prepare(nx="1048576"):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    root = Path(tempfile.mkdtemp(dir="/dev/shm",prefix="wasp107-u-ip-"))
    print("scratch",root,flush=True)
    flux = dict(np.load(U/"uStar/light.npz"))
    groups,wave = layout()
    ratios = np.full((len(wave),len(TEMPS)),np.nan)
    used,info = [],{}
    apply = jax.jit(jax.vmap(sample,in_axes=(None,None,1),out_axes=1))
    for band,limits in BOUNDS.items():
        nu = wavenumber_grid(*limits,int(nx),xsmode="premodit")[0]
        light = np.column_stack([np.interp(1.e4/nu,flux["w"+str(t)],flux["f"+str(t)]) for t in TEMPS])
        contrasts = jnp.array(light/light[:,[TEMPS.index(4400)]])
        info[band] = {}
        for key,ix,start,weights in operators(band,nu,flux):
            assert np.isfinite(weights).all()
            np.testing.assert_allclose(weights.sum(1),1.,rtol=0.,atol=3.e-12)
            path = root/(band+key+".npz")
            np.savez(path,start=start,weights=weights,ix=ix)
            info[band][key] = digest(path)
            ratios[ix] = apply(start,weights,contrasts)
            used.extend(ix)
            print(band,key,len(ix),weights.shape,flush=True)
    np.testing.assert_array_equal(np.sort(used),np.arange(len(wave)))
    np.testing.assert_allclose(ratios[:,TEMPS.index(4400)],1.,atol=4.e-12,rtol=0.)
    assert np.isfinite(ratios).all() and ratios.min()>0.
    np.savez(dest.with_name("stellar.npz"),wave=wave,temp=TEMPS,ratios=ratios)
    dest.with_name("ip.json").write_text(json.dumps(dict(folder=str(root),nx=int(nx),files=info),indent=2))
    dest.write_text(json.dumps(dict(summary="All primary and alternative detector channels covered once. Alternatives share a transit.",
        metrics=dict(predictions=dict(value=len(wave),unit="channels")))))


if __name__=="__main__":
    prepare(*sys.argv[1:])
