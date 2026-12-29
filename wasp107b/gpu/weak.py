"""Bound line-cut and padding error in depth space without storing line lists."""
import gc
import fcntl
import json
import os
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_solve

from catalog import read
from detector import sample
from grid import GASES, ROOT, OpaPremodit, geometry, teacher, wavenumber_grid
from model import composition, atmosphere
from observations import inputs, total


def depths(opa, p, art, bulk, abundance):
    t = jnp.full_like(art.pressure,p[1])
    xs = opa.xsmatrix(t,art.pressure)
    calc = atmosphere(art,[SimpleNamespace(molmass=opa.molmass)])
    y = calc(p,abundance[None,:],(xs,),bulk=bulk)
    return np.array(y)


def run():
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    precision = abs(cho_solve((np.linalg.cholesky(total(g)),True),np.eye(len(g["wave"]))))
    det = dict(np.load(ROOT/"responseA"/"detector.npz"))
    assert np.min(det["weights"])>=0.
    nu = det["nu"]
    dlog = np.log(nu[-1]/nu[0])/(len(nu)-1)
    pad = 27000
    margin = np.exp(pad*dlog)
    broad = wavenumber_grid(nu[0]/margin,nu[-1]*margin,len(nu)+2*pad,xsmode="premodit")[0]
    np.testing.assert_allclose(broad[pad:-pad],nu,rtol=1.e-11,atol=0.)
    ref = dict(np.load(ROOT/"means/fits.npz"))
    records = {}
    logical = {k:("CO2def" if k=="CO2" else k) for k in GASES}
    masses = np.array([float(np.load(ROOT/("db"+k)/"mdb.npz")["molmass"]) for k in logical.values()])
    curve = dict(np.load(ROOT/"curveMeans/profiles.npz"))
    for k in ("_p","_f"):
        ref["COcap"+k] = curve["CO_step_0.2"+k]
    for name in ("CO","CH4"):
        for sign in (-1,1):
            tag = f"{name}_{sign}_1.0"
            ref[tag+"_p"] = curve[tag][:15]
            ref[tag+"_f"] = ref["uniform_f"]
    gas = sys.argv[1]
    if gas in GASES:
        with tempfile.TemporaryDirectory(dir="/dev/shm",prefix="wasp107-weak-") as folder, (ROOT/"cuda.lock").open("a") as lock:
            os.environ["HOME"] = os.environ["TMPDIR"] = folder
            db = read(gas,float(broad[0]),float(broad[-1]),1.e-34,Path(folder))
            snap = db.to_snapshot()
            print(gas,len(snap.lines.nu_lines),flush=True)
            fcntl.flock(lock,fcntl.LOCK_EX)
            assert jax.default_backend()=="gpu" and jax.config.x64_enabled
            art,wide = geometry(nu,48),geometry(broad,48)
            # Keep the pre-existing normalized width fixed as the line count changes.
            nominal = teacher(logical[gas],nu)
            info = nominal.pre_modit_info
            gamma = float(info.ngamma_ref_grid[0])*np.median(snap.lines.nu_lines)/float(info.R)
            exponent = float(info.n_Texp_grid[0])
            rich = OpaPremodit.from_snapshot(snap,broad,auto_trange=(300.,1000.),diffmode=1,
                    broadening_resolution=dict(mode="single",value=[gamma,exponent]),profile_kernel="real_space")
            np.testing.assert_allclose(rich.pre_modit_info.ngamma_ref_grid,info.ngamma_ref_grid,rtol=1.e-7)
            del snap,db
            for tag in ("uniform","COstep","COcap","CH4step","color","COsector","CH4sector",
                        "CO_-1_1.0","CO_1_1.0","CH4_-1_1.0","CH4_1_1.0"):
                p = ref[tag+"_p"].copy()
                f = ref[tag+"_f"]
                bulk = composition(10.**p[3:10,None]*f,jnp.asarray(masses))
                i = GASES.index(gas)
                # Preserve the same pressure profile when dropping other molecular opacities.
                p[3] = p[i+3]
                y0 = depths(nominal,p,art,bulk,f[i])
                y1 = depths(rich,p,wide,bulk,f[i])[pad:-pad]
                b = np.asarray(sample(det["start"],det["weights"],abs(y1-y0)))
                item = dict(max_ppm=float(b.max()),norm_bound=float(np.sqrt(b@precision@b)))
                records[tag+"_"+gas] = item
                print(tag,gas,item,flush=True)
            del nominal,rich
            gc.collect()
    assert len(records)==11
    dest.with_name("error.json").write_text(json.dumps(records,indent=2))
    dest.write_text(json.dumps(dict(
        summary=f"Checked {gas} cutoff and padding at training states and profile endpoints. No extended catalog saved.",
        metrics={k:dict(value=v["norm_bound"],unit="noise norm") for k,v in records.items()})))


if __name__=="__main__":
    run()
