"""Summarize K-band tests with a consistent unit for each data set."""

from pathlib import Path

import numpy as np
import pandas as pd

E = Path("mceg/evidence")
PRESSURE = "rPress76 rPress77 rPress78 rPress79 rPress81 rPress82 rPress83 ePress77 ePress79 ePress81 esPress83".split()
CONDITIONED = "predict76 predict77 predict78 predict176 predict177 predict178 predictEso".split()


def group(d):
    if "frame" in d:
        d = d[d.method=="dual"]
        if "resolving" in d:
            d = d[d.resolving==60000]
        return d,["frame","component"]
    if "rrSlit" in set(d.tag):
        d = d[d.tag=="rrSlit"]
    return d,["civil"]


def methane():
    for tag in PRESSURE:
        p,_ = group(pd.read_csv(E/f"{tag}_scores.csv").query("central>=2 and scale==1 and cut==.85"))
        d,ids = group(pd.read_csv(E/f"ab{tag}_scores.csv"))
        for t,s in d.groupby("target"):
            a = s[s.proposal=="transfer"].groupby(ids).median(numeric_only=True)
            b = p[p.target==t].groupby(ids+["proposal"]).median(numeric_only=True)
            gains = b.projected.unstack()
            assert a.index.equals(gains.index)
            tests = ["power","flat","nu3","displace","oppose","both"]
            change = b.change.unstack().median()
            q = b.q.unstack()[tests].median()
            yield dict(source=tag,target=t,n=len(a),residual=a.obs.median(),
                max_width=change[tests].abs().max(),width_q=q.max(),reduce=change.reduced,
                wins=(gains.reduced>0.).sum(),transfer=a.change.median(),factor=a.factor.median(),
                cross=(a.cross_gain>0).sum(),transfer_wins=(a.gain>0).sum(),transfer_gain=a.gain.median())


def co():
    for tag in CONDITIONED:
        d,ids = group(pd.read_csv(E/f"{tag}_scores.csv"))
        f,_ = group(pd.read_csv(E/f"{tag}_profiles.csv"))
        by = ["target","window","scale"]
        scores = d.groupby(by+["scenario","proposal"]+ids).median(numeric_only=True)
        meta = f.groupby(by+ids).median(numeric_only=True)
        for k,a in scores.groupby(level=by+["scenario","proposal"]):
            b = meta.loc[k[:3]]
            assert len(a)==len(b)
            yield dict(source=tag,target=k[0],window=k[1],scale=k[2],scenario=k[3],proposal=k[4],
                n=len(a),wins=(a.gain>0).sum(),gain=a.gain.median(),q=a.q.median(),
                change=a.change.median(),obs=b.obs.median(),predicted=b.predicted.median(),
                cross=(b.cv>0).sum())


if __name__=="__main__":
    for c in "AB":
        a,b = [np.load(f"data/{tag}_{c}.npz") for tag in ("condRZ","press77")]
        for i,j in [("grid","grid"),("flux","flux"),("low_ch4","reduced"),("no_ch4","none")]:
            np.testing.assert_allclose(a[i],b[j],atol=1.e-12,rtol=0.)
    summary = pd.DataFrame(methane())
    assert summary.target.nunique()==11
    print(summary[["source","target","n","max_width","factor","cross","transfer_wins"]])
    summary.to_csv("methane_k.csv",index=False,float_format="%.9g")
    result = pd.DataFrame(co())
    result.to_csv("co_predict.csv",index=False,float_format="%.9g")
