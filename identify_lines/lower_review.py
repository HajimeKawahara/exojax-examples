"""Test the two repeated methane lower states with off-order amplitudes."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

E = Path("mceg/evidence")


def combine(names,suffix):
    return pd.concat(pd.read_csv(E/f"{name}_{suffix}.csv") for name in names)


def predict(s,c):
    for r in s[s.proposal.str.startswith("slope_")].itertuples():
        ref,comp,key = r.reference,r.component,r.proposal
        ctrl = c[(c.reference==ref)&(c.component==comp)&(c.proposal==key)&(c.order!=r.order)]
        assert not ctrl.order.duplicated().any()
        h,q = ctrl.score.sum(),ctrl.q.sum()
        g = s[(s.reference==ref)&(s.component==comp)&(s.order==r.order)&
              (s.target==r.target)&(s["mode"]==r.mode)].set_index("proposal")
        group = key.split("_")[1]
        row = dict(component=comp,order=r.order,target=r.target,reference=ref,mode=r.mode,
                   group=group,controls=len(ctrl),q=q,score=h,pixels=r.central,residual=r.residual)
        for k in ("drop_"+group,"twice_"+group,"hit","drop_gas"):
            for field in ("change","projected"):
                row[k.replace("_"+group,"")+"_"+field] = g.loc[k,field]
        for label,penalty in [("free",0.),("shrink",.3**-2)]:
            a = np.clip(h/(q+penalty),-1.,1.) if q else 0.
            row[label] = a
            row[label+"_change"] = a*r.change
            row[label+"_gain"] = a*r.projected+a*(1.-a)*r.response_norm**2
        yield row


if __name__=="__main__":
    names = sys.argv[1:]
    s,c = [combine(names,k) for k in ("scores","controls")]
    d = pd.DataFrame(predict(s,c))
    primary = pd.read_csv(E/"open.csv").query("order<=83")
    assert len(primary)==11
    d = d.merge(primary[["target","order","region"]],on=["target","order"],how="left")
    m = pd.read_csv(E/"methane_pairs.csv")
    hits = m[abs(m.v)<=20]
    for key,l in [("J8",733933),("J10",1145804)]:
        targets = hits[hits.l==l].target
        assert len(targets)==3
        d["near_"+key] = d.target.isin(targets)
    main = d[(d["group"]=="pair")&(d["mode"]=="joint")&d.region.notna()]
    assert len(main)==44 and not main.duplicated(["region","component","reference"]).any()
    print(hits[["u","l","target","v","nu","hit","ratio"]].to_string(index=False))
    for ref,g in main.groupby("reference"):
        x = g[g.near_J8|g.near_J10]
        print(ref,len(x),x[["drop_change","twice_change","shrink_change","hit_change"]].abs().max())
    d.to_csv("lower_predictions.csv",index=False,float_format="%.10g")
