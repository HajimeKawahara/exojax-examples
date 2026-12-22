"""Predict five water windows from other members of the same branches."""

import numpy as np
import pandas as pd

E = "mceg/evidence/"
ORDERS = [76,77,78,79,102,103,104,105]
HELD = [2.34201,2.34465,2.32392,2.24378,1.73535]


def scores(m):
    name = ("rrSeries" if m<104 else "rrOther")+str(m)
    a = pd.read_csv(E+name+"_scores.csv")
    d = pd.read_csv(E+f"series{m}_lines.csv").drop_duplicates(["site","ka"])
    # The response and line tables have different display precision.
    j = abs(a.target.to_numpy()[:,None]-d.site.to_numpy()).argmin(axis=1)
    np.testing.assert_allclose(a.target,d.site.to_numpy()[j],atol=1.e-9,rtol=0.)
    a["ka"] = d.ka.to_numpy()[j]
    a["band"] = "K" if m<100 else "H"
    return a[(a.central>=2)&np.isfinite(a.projected)]


def predict(d):
    # Give every night equal weight within each spectral window.
    x = d.pivot(index=["file","civil","band","ka","target"],columns="proposal",values="projected")
    daily = x.groupby(["civil","band","ka","target"]).median().reset_index()
    daily["season"] = daily.civil//10000
    daily["unchanged"] = 0.
    # Also exclude the CO 4-2 head, a known poor control.
    pool = daily[~daily.target.isin(HELD)&(abs(daily.target-2.352876)>.0008)]
    for t,test in daily[daily.target.isin(HELD)].groupby("target"):
        k, = test.ka.unique()
        band, = test.band.unique()
        for by in (["ka","band"] if band=="K" else ["ka"]):
            controls = pool[pool[by]==(k if by=="ka" else band)]
            for selection in ("season","night"):
                for group,z in test.groupby("season" if selection=="season" else "civil"):
                    train = controls[controls.season!=group] if selection=="season" else controls[controls.civil==group]
                    if train.empty:
                        continue
                    for kind in ("width","strength"):
                        cols = ["unchanged"]+[c for c in x if c.startswith(kind)]
                        gains = train.groupby("target")[cols].mean()
                        best = gains.mean().idxmax()
                        for r in z.itertuples():
                            yield dict(target=t,ka=k,by=by,selection=selection,civil=r.civil,
                                       kind=kind,sites=len(gains),nights=train.civil.nunique(),
                                       choice=best,control_gain=gains[best].mean(),
                                       positive=(gains[best]>0.).sum(),gain=getattr(r,best))


if __name__=="__main__":
    d = pd.concat([scores(m) for m in ORDERS])
    assert set(d[d.target.isin(HELD)].target)==set(HELD)
    rows = []
    for (cut,scale),g in d.groupby(["cut","scale"]):
        rows.extend(dict(cut=cut,scale=scale,**r) for r in predict(g))
    f = pd.DataFrame(rows)
    f.to_csv("width_days.csv",index=False,float_format="%.9g")
    keys = ["target","ka","cut","scale","by","selection","kind","choice"]
    out = f.groupby(keys).agg(nights=("gain","size"),controls=("sites","min"),
            positive=("gain",lambda x:(x>0).sum()),median=("gain","median"),mean=("gain","mean"))
    out.to_csv("width_choices.csv",float_format="%.9g")
    print(out.reset_index().query("cut==.85 and scale==1 and selection=='season' and by=='ka'").to_string(index=False))
