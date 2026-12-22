"""Predict the 1.98139 µm window using other AYT2 windows in other years."""

from pathlib import Path

import numpy as np
import pandas as pd

E = Path("mceg/evidence")
SITE = 1.98139


def crosscheck(name):
    d = pd.read_csv(E/(name+"_scores.csv"))
    q = d[(d.proposal=="no_h2s")|d.proposal.str.startswith("ppm",na=False)].copy()
    q["ppm"] = q.proposal.replace({"no_h2s":"ppm0"}).str[3:].astype(int)
    for (scale,cut),z in q[q.central>=2].groupby(["scale","cut"]):
        # Balance nights and windows. A held-out year contributes no pixels
        # to the abundance selection, even in its comparison windows.
        for mode in ["projected","fixed"]:
            if mode=="fixed" and scale!=1:
                continue
            a = z.pivot(index=["civil","target","file"],columns="ppm",values=mode)
            assert not a.isna().any().any()
            nights = a.groupby(["civil","target"]).median()
            for year in [2018,2020,2021]:
                later = nights.index.get_level_values("civil")//10000==year
                chosen = nights.index.get_level_values("target")==SITE
                train = nights[~later&~chosen].groupby("target").mean()
                check = nights[later&chosen].droplevel("target")
                if not len(check):
                    continue
                assert len(train)>=3
                for method in ["mean","median"]:
                    fit = train.agg(method)
                    ppm = fit.idxmax()
                    for day,row in check.iterrows():
                        yield dict(calibration=name,civil=day,cut=cut,scale=scale,metric=mode,
                                   statistic=method,controls=len(train),ppm=ppm,train=fit[ppm]-fit[0],
                                   gain=row[ppm]-row[0],baseline=row[ppm],zero=row[0])


if __name__=="__main__":
    records = [r for tag in ["rrSulfur","rrStdSulfur"] for r in crosscheck(tag)]
    daily = pd.DataFrame(records)
    assert np.isfinite(daily.gain).all()
    daily.to_csv("sulfur_transfer.csv",index=False,float_format="%.9g")
    print(daily.query("scale==1 and cut==.85").groupby(
        ["calibration","metric","statistic"]).gain.agg(["size","median","min","max"]))
