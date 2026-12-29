"""Does a structured residual survive removing CO under alternative G395H models?"""
import json
import os
from pathlib import Path

import jax
import numpy as np

from diagnose import assess
from forecast import ROOT,read
from observations import inputs,total,matched,Observation
from retrieval import Fit
from wings import row


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    g,y = inputs(),np.load(ROOT/"score/released.npy")
    ref = read("isoMeans/fits.npz")
    cases = dict(isoAll=["all"],isoNative=["reference"],pairedNative=["strict"],
                 errors=["formal","ld","broad","guard"],temperature=["gradient"],
                 atmospheres=["colored","partial","spot","noMinor","half","double"],
                 stellar=["ip_smooth","ip_wide","ip_blue"])
    profiles,metrics = {},{}
    for source,variants in cases.items():
        fits = read(source+"/fits.npz")
        for mode in variants:
            c = total(g,mode if mode in ("formal","ld","broad") else "correlated")
            keep = matched(g,.99 if mode=="strict" else 0.)[1]
            if mode=="all":
                keep[:] = True
            if mode=="guard":
                keep &= ~g["guard"]
            obs = Observation(y,c,g["wave"],mask=keep)
            h = row(np.stack([g["lo"],g["hi"]]),keep)
            for k in ("noCO","uniform"):
                sol = Fit.read(fits,k if source.startswith("iso") else mode+"_"+k)
                np.testing.assert_allclose(obs.residual(sol.y)@obs.residual(sol.y),sol.chi,atol=1.e-5)
                name = mode+"_"+k
                result = assess(g,obs,sol,ref)
                result["excess"] = h@(y-sol.y)
                result["sd"] = np.sqrt(h@c@h)
                profiles[name] = result
                a = result["peak"]
                metrics[name] = dict(value=a["p"],unit="probability")
                print(name,a["search"],round(a["stat"],2),a["p"],round(result["excess"],1),flush=True)
            out.with_name("regions.json").write_text(json.dumps(profiles,indent=2))
    out.write_text(json.dumps(dict(summary="Calibrated maximum residual for each physical model. The adjacent contrast is exploratory and selected from these same wavelengths.",metrics=metrics)))


if __name__=="__main__":
    run()
