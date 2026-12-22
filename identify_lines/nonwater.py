"""Summarize the frozen non-water screen without merging different line lists."""

from pathlib import Path

import numpy as np
import pandas as pd

E = Path("mceg/evidence")
CATALOGS = ["atomic","hrPrimary","hrMinor","hrLast","fullSmall","fullRest","hotLines",
            "ions","oxide","lanthanum","extraHits"]
FIT_TABLES = ["carrierFirst","carrierMore","carrierIons","carrierExtra"]
ID = ["library","gas","iso","source"]
SITE = ["order","target"]


def catalogs(targets):
    def collect(key):
        return pd.concat([pd.read_csv(E/f"{name}_{key}.csv").assign(library=name) for name in CATALOGS])
    counts = collect("counts")
    limits = collect("limits")
    assert not counts.duplicated(ID).any()
    assert len(limits)==len(counts)*len(targets)
    # Keep the null coverage entries for NIST, including Cs and Rb.
    df = pd.read_csv(E/"atomNIST_coverage.csv").query("n==0")
    empty = df[["atom","n","source"]].rename(columns={"atom":"gas"}).assign(iso="atom",library="atomic")
    counts = pd.concat([counts,empty],ignore_index=True)
    index = counts.merge(targets[["region",*SITE]],how="cross")
    columns = ["near","core","extreme","chemistry","v","nu","S1500"]
    d = index.merge(limits[ID+["target",*columns]],on=ID+["target"],how="left",validate="1:1")
    d["kind"] = np.where(d.library=="atomic","atom","molecule")
    d.loc[d.n==0,["near","core","extreme"]] = 0
    assert d[["n","near","core"]].notna().all().all() and (d.core<=d.near).all()
    print(len(counts),int(counts.n.sum()),"catalogue entries including duplicates")
    return d


def paired():
    d = pd.concat([pd.read_csv(E/(x+".csv")) for x in FIT_TABLES])
    metrics = ["n","clear","need","max_gain","remove","rain","other_fraction","other_gain"]
    z = d.pivot(index=SITE+ID+["temp"],columns="component",values=metrics)
    z.columns = [f"{metric}_{c}" for metric,c in z.columns]
    assert np.isfinite(z[["other_gain_A","other_gain_B"]]).all().all()
    # Compare exactly the same source, isotope and temperature for A and B.
    for k in ("max_gain","remove","rain","other_gain"):
        z[k] = np.minimum(z[k+"_A"],z[k+"_B"])
    print(len(d),"controls and target tests",z.other_gain.max(),"best transferred minimum")
    return z.reset_index()


def summary(z):
    keys = SITE+["gas"]
    opt = z.loc[z.groupby(keys).other_gain.idxmax()].copy()
    cols = keys+["library","iso","source","temp","other_gain","other_gain_A","other_gain_B",
                 "other_fraction_A","other_fraction_B"]
    opt = opt[cols].rename(columns={k:"transfer_"+k for k in ["library","iso","source","temp"]})
    # These are maxima in separate experiments. The full table also records
    # the exact source at these optima and all tests in overlapping orders.
    for key in ["max_gain","remove","rain"]:
        q = z.dropna(subset=key)
        rows = q.loc[q.groupby(keys)[key].idxmax(),keys+["library","iso","source","temp",key]]
        rows = rows.rename(columns={k:key+"_"+k for k in ["library","iso","source","temp"]})
        opt = opt.merge(rows,on=keys,how="left",validate="1:1")
    return opt


def sites(matrix,targets):
    rows = []
    for t in targets.itertuples():
        z = matrix[matrix.target==t.target]
        row = dict(region=t.region,order=t.order,target=t.target,A=t.flag_A,B=t.flag_B,
                   near=(z.near>0).sum(),center=(z.core>0).sum(),tested=z.other_gain.notna().sum())
        for k in ["max_gain","remove","rain","other_gain"]:
            best = z.loc[z[k].idxmax()]
            row[k] = best[k]
            row[k+"_gas"] = best.gas if best[k]>0 else ""
        rows.append(row)
    d = pd.DataFrame(rows)
    sky = pd.read_csv(E/"sky_gases.csv").query("training!=component")
    r2 = sky.pivot(index=SITE,columns="component",values="r2").add_prefix("sky_cross_")
    d = d.merge(r2,on=SITE,how="left",validate="1:1")
    eso = pd.read_csv(E/"shape_eso.csv").query("cut==0.85")
    d = d.merge(eso.groupby(SITE).star.median().rename("crires_star"),on=SITE,how="left")
    for tag,source in [("rrSingles","march"),("rrResolved","february")]:
        q = pd.read_csv(E/(tag+"_scores.csv")).query("cut==0.85 and proposal=='coadd'")
        q = q.groupby(SITE).agg(shape=("corr","median"),coverage=("corr","count"))
        d = d.merge(q.add_prefix(source+"_"),on=SITE,how="left")
    return d


if __name__=="__main__":
    targets = pd.read_csv(E/"open.csv")
    cat = catalogs(targets)
    pairs = paired()
    info = cat.groupby(["region",*SITE,"kind","gas"],as_index=False).agg(
        lists=("n","size"),entries=("n","sum"),near=("near","max"),core=("core","max"),
        budget=("extreme","max"),rainout=("chemistry","max"))
    matrix = info.merge(summary(pairs),on=SITE+["gas"],how="left",validate="1:1")
    assert len(targets)==18 and len(matrix)==18*138
    assert len(pairs)==22*3*165
    print(matrix.groupby("kind").agg(species=("gas","nunique"),tested=("other_gain","count")))
    detail = sites(matrix,targets)
    assert len(detail)==len(targets)
    for label,d in [("matrix",matrix),("sites",detail),("paired",pairs)]:
        d.to_csv("expanded_"+label+".csv",index=False,float_format="%.9g")
