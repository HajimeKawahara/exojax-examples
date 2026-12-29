"""Which native coordinates change the evidence relative to the same means?"""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from forecast import ROOT, read
from noise import chunks
from observations import inputs, matched, total
from odds import prior_mass
from predictive import CASES, directions


def estimate(f, key, label, obs, scale, floor):
    # The proposal density and prior are identical in both columns.
    i = list(f["labels"]).index(key)
    k = list(f["directions"]).index(label)
    use = np.min(f["points"][:, f["gas"]], axis=1) >= floor
    lw = f["log_weights"][use, i:i+2] + f["log_evidence"][i:i+2]
    norm = len(f["gas"])*np.log(11.5/(-.5-floor)) - np.log(prior_mass(len(f["gas"]), floor))
    low, high = lw.T + norm
    extra = low-high
    one = .5*(obs-f["marks"][use, k])**2
    assert np.all((extra >= one-1.e-6) | (low < -1.e20))
    # Gaussian normalization constants cancel in each molecular comparison.
    table = dict(means=low, native=high, only=low-one, omit=high+one,
                 time=high+(1.-scale**-2)*one, double_variance=high+.5*one,
                 broad=low-extra/1.1**2)
    rows = {}
    for name, points in table.items():
        z = logsumexp(points)
        w = np.exp(points-z)
        rows[name] = dict(log_z=z, ess=1./(w@w), peak=w.max())
    return rows


def run(odds, *jobs):
    out = Path(os.environ["MCEG_RESULT"])
    ref = json.loads((ROOT/odds/"comparison.json").read_text())
    g = inputs()
    c = total(g,"correlated")
    v, labels, start = directions(g,c)
    observed = v@np.load(ROOT/"score/released.npy")-start
    score = np.load("work/noise2/scores.npz")["score"]
    groups = {}
    for key, (_, cut) in CASES.items():
        bins, cols = matched(g,cut)
        for gas in ("CO","CH4"):
            label = key+"_no"+gas
            k = list(labels).index(label)
            # C v is the smallest whitened displacement producing one unit.
            h = v[k]
            a = c@h
            np.testing.assert_allclose(g["b"][bins]@a,0.,atol=1.e-7)
            np.testing.assert_allclose(h@a,1.)
            time = h@score
            part = np.sum((h@g["shared"])**2) + h@((c-g["cov"])@h)
            sd = [np.sqrt(np.sum(chunks(time[None],t)**2)+part) for t in (1,10,20,40,80)]
            groups[label] = dict(time_sd=sd, rms=np.sqrt(np.mean(a[cols]**2)),
                                 peak=np.max(abs(a[cols])), obs=observed[k], results={})
    metrics = {}
    assert len(jobs)==3*len(ref)
    for rep in range(0,len(jobs),3):
        tag = jobs[rep]
        full, co, ch4 = [read(job+"/posterior.npz") for job in jobs[rep:rep+3]]
        for label,row in groups.items():
            key, gas = label.split("_no")
            for floor in (-12,-9):
                a,b = [estimate(f,key,label,row["obs"],max(row["time_sd"]),floor)
                       for f in (full,co if gas=="CO" else ch4)]
                lbf = {k:x["log_z"]-b[k]["log_z"] for k,x in a.items()}
                i = list(full["labels"]).index(key)
                for j,x in enumerate(("means","native")):
                    expected = ref[tag][str(floor)]["log_bf"][gas][full["labels"][i+j]]
                    np.testing.assert_allclose(lbf[x],expected,atol=1.e-8)
                row["results"][tag+str(floor)] = dict(log_bf=lbf, uniform=a, omission=b)
                if floor==-12:
                    metrics[tag+"_"+label] = dict(value=lbf["native"]-lbf["omit"],unit="nat")
    out.with_name("contrasts.json").write_text(json.dumps(groups,indent=2))
    out.write_text(json.dumps(dict(summary="Marginal evidence with only the training contrast, its complement or added uncertainty. Exploratory.",metrics=metrics)))


if __name__=="__main__":
    run(*sys.argv[1:])
