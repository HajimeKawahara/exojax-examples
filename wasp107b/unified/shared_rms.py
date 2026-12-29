"""How much fine-grid structure do the fitted planets have in each overlap?"""
import json
import os
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np

from leakage import W, rows
from model import composition
from molecular import band
from passbands import U, layout, Sample
from widths import GASES, Sulfur, manifest, planets


def run(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    engine = Sulfur()
    lines,mass = engine.traces(510,["CS2"])
    grid = manifest("uMidGrid","grid")
    weights = jnp.r_[jnp.array([grid["files"][k]["mass"] for k in GASES[:7]]),mass]
    spectra,quiet = [],[]
    states = list(planets(engine))
    fn = band(engine,0,states[0][1],lines,mass)
    for key,p,y,profile,color in states:
        mix = 10.**jnp.r_[p[3:10],p[22]][:,None]*profile
        spectra.append(fn(np.ones(8),p,(mix,composition(mix,weights))))
        quiet.append(y/color)
    z,old = np.stack(spectra,axis=1),np.stack(quiet,axis=1)
    for k in ("G395H","Sing","F322W2","F444W"):
        ix,r = rows(k)
        np.testing.assert_allclose(r@z,old[layout()[0][k][ix]],atol=1.e-5,rtol=0.)
    results = {}
    for job in jobs:
        doc = json.loads((U/job/"levels.json").read_text())
        with np.load(U/job/"weights.npz") as f:
            for tag,d in doc.items():
                if not tag.endswith("/1000"):
                    continue
                mode = tag.split("/")[0]
                left,right = f[mode+"Left"],f[mode+"Right"]
                w = W[(W>=d["span"][0])&(W<=d["span"][1])]
                step = (w>=d["feature"][0])&(w<=d["feature"][1])
                x = np.c_[np.ones(len(w)),w,step]
                s = z[(W>=d["span"][0])&(W<=d["span"][1])]
                residual = s-x@np.linalg.lstsq(x,s,rcond=None)[0]
                rms = np.linalg.norm(residual,axis=0)/np.sqrt(len(w))
                k = "F322W2" if "F322W2" in job else "F444W"
                view = Sample(mode=mode,subset=(k,"G395H"))
                data = np.vstack([obs.observe(old[view.ix[name]])[i]
                                  for (name,obs),i in zip(view.obs.items(),(left,right))])
                leak = f[tag]@data
                assert np.all(abs(leak)<=rms*d["rms_per_ppm"]+1.e-6)
                results[job+"/"+tag] = dict(rms=rms.tolist(),leak=leak.tolist())
    out.with_name("rms.json").write_text(json.dumps(dict(planets=[p[0] for p in states],data=results)))
    out.write_text(json.dumps(dict(summary="Check common-spectrum RMS allowances using ExoJAX depths before instrument sampling. No stellar contamination.")))


if __name__=="__main__":
    run(*sys.argv[1:])
