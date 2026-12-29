"""Test the G395H sensitivity to weak water isotopes and the main water line list."""
import gc
import json
import os
from pathlib import Path
import tempfile

import jax
import jax.numpy as jnp
import numpy as np
from hapi import abundance

from detector import sample
from exojax.database import MdbHitran
from forecast import ROOT,read
from grid import geometry,OpaDiffgrid,OpaPremodit
from isotopes import MINOR,TEMPS,partition
from model import atmosphere
from observations import inputs,means,Observation,total
from spectroscopy import fixed_tables,line_model


def tables(nu,limits=(1860.,3700.)):
    path = Path.home()/"exojax_save2609/documents/tutorials/jupiters/H2O.hdf5"
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder/path.name).symlink_to(path)
        for i in range(1,5):
            db = MdbHitran(str(folder/"H2O"),nurange=list(limits),isotope=i,engine="vaex",gpu_transfer=False)
            snap = db.to_snapshot()
            assert np.all(snap.isotope==i)
            print("Water",i,abundance(1,i),len(snap.isotope),flush=True)
            yield OpaPremodit.from_snapshot(snap,nu,auto_trange=(300.,1000.),diffmode=1,
                    broadening_resolution=dict(mode="single",value=None),profile_kernel="real_space")


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    cov = total(g,"correlated")
    low = means(g,cov)
    raw = Observation(np.load(ROOT/"score/released.npy"),cov,g["wave"],mask=g["use"])
    det = read("responseA/detector.npz")
    nu = det["nu"]
    art = geometry(nu,48)
    states = {}
    for k in ("isoMeans","isoNative"):
        ref = read(k+"/fits.npz")
        for name in ("uniform","noCH4","noCO"):
            states[k+"_"+name] = tuple(ref[name+t] for t in ("_p","_f","_chi","_y"))
    grid = {k:[] for k in states}
    for opa in tables(nu):
        for k,(p,*_) in states.items():
            grid[k].append(np.asarray(opa.xsmatrix(jnp.full_like(art.pressure,p[1]),art.pressure)))
        del opa
        gc.collect()
    for name in MINOR:
        tab = OpaDiffgrid(line_model(name,nu),TEMPS,art.pressure)
        for k,(p,*_) in states.items():
            grid[k].append(np.asarray(tab.xsmatrix(jnp.full_like(art.pressure,p[1]))))
        del tab
        gc.collect()
    gases,base = fixed_tables(art,states)
    masses = jnp.array([s.molmass for s in gases])
    trans = jax.jit(atmosphere(art,gases))
    def project(y):
        return np.asarray(sample(det["start"],det["weights"],y))
    report,values = {},{}
    for k,(p,f,_,y) in states.items():
        main,extra,bulk = partition(p,f,np.ones(2),masses)
        x = tuple(map(jnp.asarray,base.pop(k)))
        a,b,c,d,*minor = map(jnp.asarray,grid.pop(k))
        carbon = tuple(zip(minor,extra))
        pred = project(trans(p,main,x,carbon,bulk))
        np.testing.assert_allclose(pred,y,atol=1.e-4,rtol=0.)
        water = (10.**p[3])*main[0]
        tests = {"minor":((b,water),(c,water),(d,water)),
                 "HDO":((b,water),(c,water),(d,10.*water))}
        results = report[k] = {}
        for label in (*tests,"HITRAN"):
            # HITRAN already weights line strengths by terrestrial abundance.
            # For the HDO stress case keep main and oxygen isotopes fixed.
            src = (a,)+x[1:] if label=="HITRAN" else x
            fraction = 1. if label=="HITRAN" else abundance(1,1)
            r = main.at[0].multiply(fraction)
            z = project(trans(p,r,src,carbon+tests.get(label,tests["minor"]),bulk))
            values[k+"_"+label] = z-y
            w,m = [o.white(o.observe(z-y)) for o in (raw,low)]
            shift = [o.logp(z)-o.logp(y) for o in (raw,low)]
            results[label] = dict(native=np.linalg.norm(w),means=np.linalg.norm(m),
                added=np.sqrt(max(0.,w@w-m@m)),native_gain=shift[0],means_gain=shift[1],
                added_gain=shift[0]-shift[1])
        print(k,results,flush=True)
    np.savez(out.with_name("changes.npz"),**values)
    out.with_name("water.json").write_text(json.dumps(report,indent=2))
    out.write_text(json.dumps(dict(summary="Water line-list, terrestrial minor species and tenfold HDO sensitivity at the fixed G395H states. No isotope claim.",
        metrics={k:dict(value=r["minor"]["added"],unit="conditional noise norm") for k,r in report.items()})))


if __name__=="__main__":
    run()
