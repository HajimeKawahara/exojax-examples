"""Choose X-shooter settings on controls and summarize by observing date."""

from pathlib import Path

from astropy.io import fits
import numpy as np
import pandas as pd


def read(kind):
    return pd.concat([pd.read_csv(p) for p in sorted(Path("mceg/evidence").glob(f"x*_{kind}.csv"))],
                     ignore_index=True)


def review():
    dates = {}
    for path in Path("data").glob("ADP.*.fits"):
        h = fits.getheader(path)
        dates[h["ARCFILE"]] = h["DATE-OBS"][:10]
    f,s = read("fits"),read("scores")
    key = ["file","library"]
    choice = key+["R","mix"]
    assert set(f.file)==set(dates) and len(f)==len(f.drop_duplicates(choice))
    assert len(s)==len(s.drop_duplicates(choice+["target","cut","proposal"]))
    f["date"] = f.file.map(dates)
    f["relative"] = f.mad/f.groupby(key).mad.transform("min")
    f["local"] = f.relative==1.
    # Each library has equal weight in the choice of a common resolution
    # and mixture for the exposure. Use only the off-target residuals.
    global_key = ["file","R","mix"]
    v = f.groupby(global_key).relative.median().reset_index()
    a = v.loc[v.groupby("file").relative.idxmin(),global_key]
    f = f.merge(a.assign(common=True),on=global_key,how="left",validate="m:1")
    f["common"] = f.common.eq(True)
    assert (f.groupby(key)[["local","common"]].sum()==1).all().all()
    f[f.local|f.common].to_csv("x_selected.csv",index=False,float_format="%.10g")
    b = s.merge(f,on=list(s.columns.intersection(f.columns)),validate="m:1")
    assert len(b)==len(s)
    # Count visits for each proposal. File-level summaries protect the
    # near-best check from overweighting visits with more eligible settings.
    out = []
    grouping = ["date","library","target","cut","proposal"]
    for method,keep in [("local",b.local),("common",b.common),("near",b.relative<=1.1)]:
        scores = b[keep].groupby(grouping+["file"])[
            ["q","projected","fixed","obs","change","central","bounds"]].median()
        for k,z in scores.groupby(grouping):
            out.append(dict(zip(grouping,k))|dict(method=method,visits=len(z),
                       improved=(z.projected>0).sum(),better_fixed=(z.fixed>0).sum(),
                       **z.median().to_dict()))
    pd.DataFrame(out).to_csv("x_dates.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    review()
