"""Compare proposed water displacements with local control lines."""

from pathlib import Path

import pandas as pd

E = Path("mceg/evidence")


def scores(key):
    d = pd.read_csv(E/f"freq{key}_scores.csv")
    lines = pd.read_csv(E/f"freq{key}_lines.csv")
    # The line and score tables store the target to 12 and 10 digits.
    d = d.merge(lines[["u","l","test","target"]].round({"target":9}),on="target",validate="m:1")
    d = d.query("before>=2 and after>=2 and abs(rv_shift)<2.95 and blur<7.95").copy()
    d["source"] = d.star.str.replace(" ","")
    ids = ["test","u","l"]
    g = d.groupby(ids+["source","variant"]).gain.median().unstack()
    z = d.dropna(subset="shift").groupby(ids+["source","shift"]).gain.median().unstack()
    assert z.notna().all().all() and z[0.].abs().max()<1.e-6
    f = g[["proposal","omit"]].copy()
    f["best"] = z.idxmax(axis=1)
    f["better"] = f.proposal>0.
    f["present"] = f.proposal>f.omit
    s = f.groupby(ids).agg(stars=("better","size"),wins=("better","sum"),
                          over_omit=("present","sum"),median_gain=("proposal","median"),
                          median_peak=("best","median"))
    s["pooled_peak"] = z.groupby(ids).sum().idxmax(axis=1)
    other = z.groupby(ids).transform("sum")-z
    peaks = other.idxmax(axis=1).groupby(ids)
    s.loc[s.stars>1,"drop_one_min"] = peaks.min()
    s.loc[s.stars>1,"drop_one_max"] = peaks.max()
    s = lines.merge(s.reset_index(),on=ids,how="left",validate="1:1")
    counts = ["stars","wins","over_omit"]
    s[counts] = s[counts].fillna(0).astype(int)
    s["candidate"] = key
    s["shift"] = 2.*(1.e4/s.target-s.ref)
    s["usable"] = s.stars>=4
    p = s[s.test].iloc[0]
    controls = s[s.usable&~s.test]
    print(key,p.stars,p.wins,p.over_omit,p.pooled_peak,len(controls),
          sum(controls.median_gain>=p.median_gain),flush=True)
    return s, f.reset_index().assign(candidate=key), z.groupby(ids).median()


if __name__=="__main__":
    data = [scores(k) for k in "ABCHKRS"]
    for j,tag in enumerate(("controls","stars")):
        pd.concat([a[j] for a in data]).to_csv("frequency_"+tag+".csv",index=False,float_format="%.10g")
