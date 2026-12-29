"""Measure the effects of bin phase, weighting and isolated parts of the CO band."""
import json
import os
from pathlib import Path

import jax
import numpy as np

from forecast import read
from isotopes import load_iso
from observations import inputs, Observation, total
from recovery import operators
from retrieval import fit, forward, output_metrics


def run():
    dest = Path(os.environ["MCEG_RESULT"])
    y = np.load(dest.parent.parent/"score/released.npy")
    g = inputs()
    c = total(g,"correlated")
    samples = operators(g,c)
    for key in ("native","published_edges"):
        del samples[key]
    for obs in samples.values():
        obs.data = obs.observe(y)
    for i in (1207,1467,1480,1605):
        mask = g["use"] & ~(g["d"]&(g["col"]==i))
        samples["drop"+str(i)] = Observation(y,c,g["wave"],mask=mask)
    base = read("isoMeans/fits.npz")
    native = read("isoNative/fits.npz")
    _,_,_,pred = load_iso()
    fn = jax.jit(pred)
    fits,results = {},{}
    for case,obs in samples.items():
        rows = ["uniform","noCO","ratio0.0-1.0"]
        ref = native
        if obs.project is not None:
            rows += ["noCH4","noSO2","color","noH2O","noCO2"]
            ref = base
        for tag in rows:
            label = case+"_"+tag
            scale = np.array([0.,1.]) if tag.startswith("ratio") else np.ones(2)
            calc = forward(lambda p,f:fn(p,f,scale),ref.get(tag+"_f",ref["uniform_f"]))
            sol = fit(obs,calc,ref[tag+"_p"],ref[tag+"_free"],name=label)
            if not sol.status:
                sol = fit(obs,calc,sol.p,sol.free,name=label+"_retry")
            sol.pack(fits,label)
            results[label] = sol
        fits[case+"_rows"] = len(obs.data)
        np.savez(dest.with_name("fits.npz"),**fits)
    dest.write_text(json.dumps(dict(summary="Full atmospheric refits with identical photon support and single-column exclusions.",
                                   metrics=output_metrics(results))))


if __name__=="__main__":
    run()
