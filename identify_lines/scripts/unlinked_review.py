"""Use companion transitions alone to predict a withheld water line."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from check_atlas import C
from ritz import measurements

E = Path("mceg/evidence")


def rejected(sites):
    # Recover rows that an inner join to the final energy network drops.
    labels = sites[sites.kind=="unlinked"].set_index("u").labels
    net = pd.read_csv(E/"network.csv",index_col="level")
    assert labels.index.intersection(net.index).empty
    terms = np.load("data/levels.npz")["pok"]
    extra = pd.concat([net.labels,labels]).to_frame()
    rows = []
    for u,l,nu,input_unc,adj,tag in measurements(extra):
        if u in labels.index and l in net.index:
            proposed = terms[l]+net.at[l,"delta"]+abs(nu)-terms[u]
            rows.append(dict(u=u,l=l,tag=tag,signed_nu=nu,initial=input_unc,adjusted=adj,
                             lower_unc=net.at[l,"unc"],implied_delta=proposed))
    return pd.DataFrame(rows)


def pick(scores):
    # A flat response gives zero correction. Otherwise break ties by |shift|.
    best = scores[scores>=scores.max()-1.e-9]
    return min(best.index,key=abs)


def summarize(row,data):
    a = data[data.core>=3]
    n = a.groupby("l").component.nunique()
    a = a[a.l.isin(n[n==2].index)]
    test = a[a.primary]
    train = a[~a.primary&~a.listed]
    out = dict(test=not test.empty,companions=train.l.nunique())
    if train.empty:
        return out
    assert not train.l.isin(test.l).any()
    curves = train[~train.omit].groupby(["delta","l"]).gain.sum().unstack()
    assert not curves.isna().any().any()
    gain = curves.sum(axis=1)
    delta = pick(gain)
    loo = [pick(gain-s) for _,s in curves.items()] if curves.shape[1]>1 else []
    out.update(delta=delta,train=gain.at[delta],train_reverse=gain.at[-delta],
               train_drop=train[train.omit].gain.sum(),positive=(curves.loc[delta]>0).sum(),
               loo_agree=sum(abs(d-delta)<=.080001 for d in loo),
               loo_n=len(loo),boundary=abs(delta)==.6)
    if test.empty:
        return out
    assert test.l.nunique()==1
    for c,z in test.groupby("component"):
        grid = z[~z.omit].set_index("delta")
        response = grid.loc[delta]
        assert len(grid)==31
        out["gain_"+c] = response.gain
        out["q_"+c] = response.q
        out["drop_"+c] = z[z.omit].gain.item()
        out["reverse_"+c] = grid.at[-delta,"gain"]
        out["core_"+c] = response.central
        out["mean_"+c] = response["mean"]
    out["best_test"] = pick(test[~test.omit].groupby("delta").gain.sum())
    out["predicted_v"] = C*np.log(1.e4/(row.nu+delta-row.dl)/row.target)
    out["both"] = all(out["gain_"+c]>max(1.e-8,out["drop_"+c],out["reverse_"+c])
                      for c in "AB")
    out["sensitive"] = min(out["q_A"],out["q_B"])>=1.
    return out


def review(d,lines):
    sites = lines[lines.search&lines.preferred]
    assert sites.u.is_unique and lines.u.nunique()==52
    # Retain the control whose designated test wavelength misses all orders.
    missing = lines[~lines.u.isin(sites.u)].drop_duplicates("u")
    assert missing.kind.eq("control").all()
    extra = rejected(sites)
    extra.to_csv("unlinked_records.csv",index=False,float_format="%.11g")
    assert (extra.signed_nu<0).all()
    d = d[d.preferred].merge(lines[["u","l","order","edge","S"]],
                             on=["u","l","order"],validate="m:1")
    d = d[d.edge>=65.]
    rows = []
    for row in sites.itertuples():
        z = d[d.u==row.u]
        # Keep the stronger of overlapping companion windows and never
        # train within one window diameter of the held-out transition.
        kept = [row.wave]
        for r in z[~z.primary&~z.listed].sort_values("S",ascending=False).drop_duplicates("l").itertuples():
            if min(abs(C*np.log(r.site/np.array(kept))))<130.:
                z = z[z.l!=r.l]
            else:
                kept.append(r.site)
        for model in ["atlas","column"]:
            for cut in (0.,.85):
                meta = dict(kind=row.kind,target=row.target,u=row.u,l=row.l,model=model,
                            cut=cut,prior=row.prior,original_v=row.v,S=row.S)
                result = summarize(row,z[(z.model==model)&(z.cut==cut)])
                rows.append(meta|result)
    for row in missing.itertuples():
        for model in ["atlas","column"]:
            for cut in (0.,.85):
                rows.append(dict(kind=row.kind,target=row.target,u=row.u,model=model,
                                 cut=cut,prior=row.prior,test=False))
    return pd.DataFrame(rows)


if __name__=="__main__":
    d = pd.concat([pd.read_csv(E/(p+".csv")) for p in sys.argv[1:]])
    lines = pd.read_csv(E/"unlinked_lines.csv")
    key = ["u","l","order","component","model","cut"]
    assert d.groupby(key).size().eq(32).all()
    assert d.groupby(key).omit.sum().eq(1).all()
    assert abs(d[d.delta==0].gain).max()<1.e-8
    out = review(d,lines)
    out.to_csv("unlinked_predictions.csv",index=False,float_format="%.10g")
    print(out.groupby(["kind","model","cut"])[["delta","best_test","both"]].count())
