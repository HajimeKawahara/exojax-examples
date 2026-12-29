"""Compare pressure sensitivity in the strong and weak parts of convolved molecular bands."""
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from forecast import read
from isotopes import load_iso
from model import composition, Rs, RJ, gravity_jupiter
from observations import inputs, target_mask
from retrieval import index
from training import cloud_pressure


def run(all_layers=False):
    dest = Path(os.environ["MCEG_RESULT"])
    art,grid,_,pred = load_iso()
    engine = jax.jit(pred)
    masses = jnp.array([t.molmass for t in grid])
    pressure = np.asarray(art.pressure)
    g = inputs()
    result,arrays = {},dict(pressure=pressure)
    for source in ("isoMeans","isoNative","isoAll"):
        data = read(source+"/fits.npz")
        p = data["uniform_p"]
        radius = np.sqrt(p[0]*1.e-6)*p[11]*Rs
        mu = composition(10.**p[3:10],masses)[0]
        h,lower = art.atmosphere_height(jnp.full_like(art.pressure,p[1]),jnp.full_like(art.pressure,mu),
                                         radius,gravity_jupiter(radius/RJ,p[10]))
        r = np.interp(-3.,np.log10(pressure),np.asarray(lower+h*.5))*radius/RJ
        result[source] = dict(cloud_bar=cloud_pressure(art,grid,p),mu=float(mu),mbar_RJ=r)
        if source=="isoAll":
            continue
        targets = (("CO",("uniform","COcap")),("CH4",("uniform","CH4step","CH4sector")))
        if all_layers:
            targets = [(gas,("uniform",)) for gas in ("H2O","CO2","CO","CH4","SO2")]
        for gas,states in targets:
            for tag in states:
                label = source+"_"+tag+"_"+gas
                profile = data[tag+"_f"]
                row = index(gas)
                p = data[tag+"_p"]
                parts = [profile]
                if tag+"_other" in data:
                    parts += [data[tag+"_other"]]
                mixtures = [composition(10.**p[3:10,None]*v,masses) for v in parts]
                def calc(scale, coupled=False):
                    factor = np.ones_like(profile)
                    factor[row] = scale
                    y = [np.asarray(engine(p,v*factor,bulk=None if coupled else b)) for v,b in zip(parts,mixtures)]
                    return y[0] if len(y)==1 else (y[0]+2.*y[1])/3.
                y = calc(1.)
                np.testing.assert_allclose(y,data[tag+"_y"],atol=1.e-5,rtol=0.)
                contribution = y-calc(0.)
                # Fixed background, scale height and mixing of the other absorbers.
                def kernels(coupled):
                    return np.array([(calc(10.**v,coupled)-calc(10.**-v,coupled))/.002
                                     for v in np.eye(len(pressure))*.001]).T
                J = kernels(False)
                assert J.min()>-1.e-5
                J = np.maximum(J,0.)
                np.testing.assert_allclose(J.sum(1),(calc(10.**.001)-calc(10.**-.001))/.002,
                                           atol=.0001,rtol=3.e-6)
                arrays[label+"_response"] = J
                arrays[label+"_contribution"] = contribution
                if all_layers:
                    coupled = kernels(True)
                    delta = coupled.sum(1)-data["uniform_native_jac"][:,3+row]
                    print(label,"summed derivative error (ppm/dex)",np.abs(delta).max(),flush=True)
                    assert np.abs(delta).max()<.01
                    arrays[label+"_coupled"] = coupled
                mask = target_mask(g,gas) if gas in ("CO","CH4") else g["use"]
                lo,hi = np.quantile(contribution[mask],[.25,.75])
                subsets = dict(all=mask,weak=mask&(contribution<=lo),strong=mask&(contribution>=hi))
                if gas=="CH4":
                    subsets["blue"] = g["use"]&(g["wave"]>=3.05)&(g["wave"]<3.28)
                rows = {}
                for k,use in subsets.items():
                    a = J[use].sum(0)
                    a /= a.sum()
                    v = np.interp([.1,.5,.9],np.cumsum(a)-.5*a,np.log10(pressure))
                    rows[k] = dict(n=int(use.sum()),bar=(10.**v).tolist(),
                        upper=a[pressure<.2*data["cloud_bar"]].sum(),mean_ppm=contribution[use].mean())
                result[label] = rows
                print(label,rows,flush=True)
    np.savez(dest.with_name("kernels.npz"),**arrays)
    dest.with_name("pressure.json").write_text(json.dumps(result,indent=2))
    dest.write_text(json.dumps(dict(summary="Opacity-only layer responses at fixed bulk. The pressures depend on the atmospheric solution.",
        metrics={k:dict(value=v["all"]["bar"][1],unit="bar") for k,v in result.items() if "all" in v})))


if __name__=="__main__":
    run(sys.argv[1:]==["uniform"])
