"""Re-evaluate the native and public fit minima directly at two finer ExoJAX grids."""
import gc
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np

from detector import matrix
from exact import compare, SPECIES
from forecast import read
from grid import geometry, wavenumber_grid
from instruments import nircam, project
from observations import inputs, Observation, total
from refits import extraction
from retrieval import Fit


def run(source,*tags):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    fits = read(source+"/fits.npz")
    prefix = "sing_" if source=="singFits" else ""
    g = inputs()
    if prefix:
        data = read("singData/public.npz")
        public = data["wave"],data["width"]
        obs = extraction(data,"sing")
    else:
        public = None
        obs = Observation(np.load("work/gpu/score/released.npy"),total(g,"correlated"),g["wave"],
                          mask=g["use"] if source=="isoNative" else None)
    pc = float(read("isoMeans/fits.npz")["cloud_bar"])
    seeds = {k:Fit.read(fits,prefix+k) for k in tags}
    states = {k:s.p for k,s in seeds.items()}
    cam = {}
    if source=="isoNative":
        for suffix in ("Means","Native"):
            states["sulfur"+suffix] = read("chem"+suffix+"/chemistry.npz")["sulfurColor_p"]
        edges,r,band = nircam()
        cam = dict(edges=edges,band=band,names=list(states))
    models = {}
    for n in (132,264):
        nu = wavenumber_grid(1860.,3700.,2097152*(n//132),xsmode="premodit")[0]
        art = geometry(nu,n,top=1.e-10,bottom=10.)
        high = compare(nu,art,SPECIES,states,pc,None,True,isotope=True)
        ip = matrix(nu,g,public=public,order=32 if public else 7)
        models[n] = {k:ip@y for k,y in high.items()}
        if cam:
            y = np.column_stack(list(high.values()))
            if n==132:
                cam["coarse"] = project(nu,y,edges,r,order=32)
            else:
                for key,factor,shift,temp in (("reference",1.,0.,4400),("wide",.85,0.,4400),
                      ("narrow",1.15,0.,4400),("blue",1.,-.0005,4400),
                      ("red",1.,.0005,4400),("cool",1.,0.,4000)):
                    cam[key] = project(nu,y,edges+shift,r*factor,order=40,temp=temp)
            del y
        del high,ip,art
        gc.collect()
    budget = json.loads(Path("work/gpu/superfineIso/check.json").read_text())["line_budget"]
    result = {}
    for name,seed in seeds.items():
        a,b = models[132][name],models[264][name]
        w = lambda x:obs.white(obs.observe(x))
        diff = w(b-a)
        direct = obs.residual(b)
        np.testing.assert_allclose(np.linalg.norm(obs.residual(seed.y))**2,seed.chi,atol=1.e-4)
        # Linear sensitivity to the retrieval grid at the direct spectrum.
        err = np.r_[w(b-seed.y),np.zeros(3)]
        dp = np.linalg.lstsq(seed.jac,err,rcond=1.e-7)[0]
        result[name] = dict(fit=seed.cost,direct=direct@direct+seed.penalty,
                            fine=np.linalg.norm(obs.residual(a))**2+seed.penalty,
                            change=np.linalg.norm(diff),sensitivity=np.linalg.norm(diff)+budget,
                            retrieval_error=np.linalg.norm(err),linear_shift=dp.tolist(),
                            projected=np.linalg.norm(err-seed.jac@dp))
        print(name,result[name],flush=True)
    if cam:
        for name in ("sulfurMeans","sulfurNative"):
            a,b = models[132][name],models[264][name]
            penalty = np.linalg.norm((states[name][3:5]-[.096,.67])/[.005,.02])**2
            result[name] = dict(sensitivity=np.linalg.norm(w(b-a))+budget,
                                direct=np.linalg.norm(obs.residual(b))**2+penalty)
        print("Camera grid discrepancy in ppm",np.max(abs(cam["coarse"]-cam["reference"]),axis=0))
        np.savez(dest.with_name("camera.npz"),**cam)
    np.savez(dest.with_name("direct.npz"),**models[264],**{"lower_"+k:y for k,y in models[132].items()})
    dest.with_name("resolution.json").write_text(json.dumps(result,indent=2))
    dest.write_text(json.dumps(dict(summary="Direct spectral and pressure refinement at the nonlinear optima. Review the opacity sensitivity allowance.",
                   metrics={k:dict(value=v["sensitivity"],unit="noise norm") for k,v in result.items()})))


if __name__=="__main__":
    run(*sys.argv[1:])
