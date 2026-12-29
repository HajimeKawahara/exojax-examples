"""Separate the target contribution in each training-only calibration alternative."""
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from detector import matrix
from grid import ROOT
from model import atmosphere
from isotopes import load_iso
from observations import inputs, TARGETS
from retrieval import forward, index
from stress import fractional, spot_factor


def run():
    dest = Path(os.environ["MCEG_RESULT"])
    ref = dict(np.load(ROOT/"means/fits.npz"))
    isotope = dict(np.load(ROOT/"isoMeans/fits.npz"))
    curve = dict(np.load(ROOT/"curveMeans/profiles.npz"))
    stress = dict(np.load(ROOT/"stress/fits.npz"))
    g = inputs()
    art,grid,high,predict = load_iso()
    nu = np.asarray(art.nu_grid)
    isotope_engine = jax.jit(predict)
    engine = lambda p,f:isotope_engine(p,f,np.zeros(2))
    dense = jax.jit(lambda p,f:high(p,f,np.zeros(2)))
    spot = spot_factor(nu)
    from detector import sample
    with np.load(ROOT/"responseA/detector.npz") as det:
        start,weights = jnp.asarray(det["start"]),jnp.asarray(det["weights"])
    vary = atmosphere(art,grid,gradient=True)
    gradient = jax.jit(lambda p,f:sample(start,weights,vary(p,f)))
    values = {}
    for gas,preferred in zip(TARGETS,("uniform","CH4step")):
        f = ref[preferred+"_f"].copy()
        f[index(gas)] = 0.
        off = forward(engine,f)
        check = off(ref[preferred+"_p"])
        np.testing.assert_allclose(check,ref[preferred+"_without_"+gas],atol=2.e-5,rtol=0.)
        values[gas+"_jac"] = isotope[preferred+"_off_"+gas]
        values[gas+"_principal"] = check-isotope[preferred+"_without_"+gas]
        for k in isotope:
            if k.startswith("ratio") and k.endswith("_p"):
                scale = np.array(k[5:-2].split("-"),float)
                alt = np.array(isotope_engine(isotope[k],f,scale))
                values[gas+"_"+k[:-2]] = alt-isotope["uniform_without_"+gas]
        values[gas+"_reference"] = off(curve["reference_p"])
        for k in ("base","correlated","formal","broad","ld","strict","guard","fixed","floating"):
            values[gas+"_"+k] = off(stress[k+"_p"])
        values[gas+"_cloud"] = off(ref["color_p"])
        values[gas+"_spot"] = fractional(off,spot)(stress["spot_p"])
        values[gas+"_partial"] = fractional(off)(stress["partial_p"])
        values[gas+"_gradient"] = np.asarray(gradient(stress["gradient_p"],f))
        for name in ("T_mbar_K",gas):
            for sign in (-1,1):
                k = f"{name}_{sign}_1.0"
                if k in curve:
                    values[gas+"_"+k] = off(curve[k][:15])
        print(gas,"omission responses computed",flush=True)
    for k in ("full","outside","quarter","hot","cool","red","blue","wide","narrow",
              "plus","minus","static","smooth"):
        ip = matrix(nu,g,variant=k)
        p = stress["ip_"+k+"_p"]
        f = ref["uniform_f"]
        np.testing.assert_allclose(ip@np.array(dense(p,f)),stress["ip_"+k+"_y"],atol=1.e-5,rtol=0.)
        for gas in TARGETS:
            off = f.copy()
            off[index(gas)] = 0.
            values[gas+"_ip_"+k] = ip@np.array(dense(p,off))
        print(k,"checked",flush=True)
    np.savez(dest.with_name("null.npz"),**values)
    dest.write_text(json.dumps(dict(summary="Omission responses evaluated for the instrument, cloud, and fitted-parameter controls.",
                    metrics=dict(arrays=dict(value=len(values),unit="arrays")))))


if __name__=="__main__":
    run()
