"""Are the fixed points used for the power ceilings credible on this exposure?"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import binom, chi2

from forecast import read, ROOT, NOISE
from increment import comparison
from observations import inputs, Observation, total
from pairs import PRIMARY


def check(z):
    q = z@z
    n = len(z)
    p = chi2.cdf(q,n)
    count = int(np.sum(abs(z)<ndtri(.95)))
    low,high = binom.ppf([.005,.995],n,.9)
    return dict(n=n,chi=q,p=2.*min(p,chi2.sf(q,n)),coverage=count/n,expected=[low/n,high/n],
                accepted=bool(.005<=p<=.995 and low<=count<=high))


def evaluate(obs,models,par):
    # These are diagnostics for fixed states. Selection on the means makes the
    # absolute checks approximate. The conditional contrasts were scored separately.
    answer,states = {},{}
    for key,pred in models.items():
        p = par[key.split("_without")[0]+"_p"]
        stars = p[3:5] if key=="sulfurColor" else p[10:12]
        z = obs.residual(pred)
        both = np.r_[z,(stars-[.096,.67])/[.005,.02]]
        states[key] = both
        one,two = check(z[~obs.d]),check(z[obs.d])
        joint = check(both)
        answer[key] = dict(NRS1=one,NRS2=two,joint=joint,
           ok=bool(one["accepted"] and two["accepted"] and joint["p"]>=.01))
    pairs = {}
    for gas,(a,b) in PRIMARY.items():
        h,k = states[a],states[b]
        pairs[gas] = comparison((h-k)@(h-k),.5*(k@k-h@h))
    return dict(states=answer,pairs=pairs)


if __name__=="__main__":
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    y = np.load(ROOT/"score/released.npy")
    pars = read("isoMeans/fits.npz")|read("localChem/chemistry.npz")
    xs = read("superfineIso/depths.npz")
    result = {k:evaluate(Observation(y,total(g,k),g["wave"]),xs,pars) for k in NOISE}
    a = read("calibrated/calibration.npz")
    obs = Observation(y,total(g,"correlated"),g["wave"])
    for v in a["variants"]:
        result["response_"+v] = evaluate(obs,dict(zip(a["names"],a[v].T)),pars)
    baseline = result["correlated"]
    power = json.loads((ROOT/"oracle/power.json").read_text())
    for gas,pair in PRIMARY.items():
        row = power[gas]["-".join(pair)]["scenarios"]["correlated"]
        np.testing.assert_allclose(baseline["pairs"][gas]["d"],row["d"])
        print(gas,baseline["pairs"][gas])
        for key in pair:
            report = baseline["states"][key]
            print(key,report["ok"],[(r,round(report[r]["p"],5),round(report[r]["coverage"],4))
                                        for r in ("NRS1","NRS2","joint")])
    dest.with_name("points.json").write_text(json.dumps(result,indent=2))
    dest.write_text(json.dumps(dict(summary="Checked absolute fit and pairwise differences of the G395H sensitivity points. Other visits need their own check.",
                metrics={k:dict(value=t["gain"],unit="nat") for k,t in baseline["pairs"].items()})))
