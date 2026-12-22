"""Predict one CO bandhead from the other two across independent seasons."""

import sys
import numpy as np
import pandas as pd

E = "mceg/evidence/"
HEADS = [2.29338,2.32248,2.352295]
LIMITS = dict(mix=2.,narrow=1.,wide=1.,no_ch4=1.)


def run(name,rr,eso,legacy):
    x = pd.concat([pd.read_csv(E+rr+str(m)+"_scores.csv") for m in [76,77,78]])
    x["season"] = x.civil//10000
    y = pd.read_csv(E+eso+"_scores.csv").query("power==60000 and method=='dual'").copy()
    y["season"] = "CRIRES+"
    z = pd.read_csv(E+legacy+"_scores.csv").query("R==100000").rename(columns={"variant":"proposal"})
    z["score"] = (z.projected+z.q)/2.
    z["season"] = "CRIRES"
    rows = []
    for (cut,scale),a in x.groupby(["cut","scale"]):
        b = y[(y.cut==cut)&(y.scale==scale)]
        # Legacy data have a different whitening model and no Gaussian blend modes.
        full = pd.concat([a,b]+([z] if cut==.85 and scale==1 else []))
        full = full[full.target.isin(HEADS)&full.proposal.isin(LIMITS)&(full.q>1.e-10)]
        np.testing.assert_allclose(2*full.score-full.q,full.projected,atol=2.e-8)
        train = full[full.civil.notna()]
        group = ["season","civil","target","proposal"]
        avg = train.groupby(group)[["score","q"]].mean().reset_index()
        for (season,t,lab),test in full.groupby(["season","target","proposal"]):
            controls = avg[(avg.season!=season)&(avg.target!=t)&(avg.proposal==lab)]
            if controls.target.nunique()!=2:
                continue
            # Average each band's normal equations over its observed nights.
            h,q = controls.groupby("target")[["score","q"]].mean().sum()
            alpha = np.clip(h/q,0.,LIMITS[lab])
            gain = 2.*alpha*test.score-alpha**2*test.q
            nights = gain.groupby(test.civil).median()
            rows.append(dict(cut=cut,scale=scale,target=t,proposal=lab,season=season,
                             train_nights=controls.civil.nunique(),alpha=alpha,free=h/q,
                             samples=len(test),positive=(gain>0).sum(),median=gain.median(),
                             fixed=(test.projected>0).sum(),fixed_median=test.projected.median(),
                             nights=len(nights),better=(nights>0).sum(),
                             night_median=nights.median() if len(nights) else np.nan))
    result = pd.DataFrame(rows)
    result.to_csv(name+".csv",index=False,float_format="%.10g")
    print(result.query("proposal=='mix' and scale==1 and cut==.85").to_string(index=False))


if __name__=="__main__":
    run(*sys.argv[1:])
