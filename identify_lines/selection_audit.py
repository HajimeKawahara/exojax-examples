"""Retrospective sign sensitivity for four fixed contrasts on shared nights."""

from pathlib import Path

import numpy as np
import pandas as pd

E = Path("mceg/evidence")


def contrasts():
    def site(file,target,proposal):
        d = pd.read_csv(E/file)
        q = d.query("target==@target and proposal==@proposal and cut==.85 and scale==1 and central>=2")
        return q.groupby("civil").projected.median()
    a = site("rrLocal100_scores.csv",1.78675,"spin")
    b = -site("rrSulfur_scores.csv",1.98139,"no_seven")
    c = pd.concat([pd.read_csv(E/f"beamCal{tag}.csv") for tag in ("Spring","Outer","March")])
    q = c.query("cut==.85 and method=='cross' and calibration=='finite' and alternative=='old'")
    h = q.groupby(["civil","order"]).gain.median().unstack()
    d = pd.DataFrame(dict(water_H=a,sulfide=b,ammonia_81=h[81],ammonia_82=h[82]))
    assert d.count().tolist()==[20,20,17,17] and len(d)==20
    return d


def signs(d,unit):
    # One common sign per date or season preserves within-block dependence.
    # Sign symmetry and independence between blocks are hypothetical here.
    a = np.sign(d.fillna(0.).to_numpy())
    n = (a!=0).sum(axis=0)
    scale = np.sqrt(n)
    obs = a.sum(axis=0)/scale
    count = np.zeros((2,len(n)),int)
    total = 1<<len(d)
    for start in range(0,total,8192):
        k = np.arange(start,min(start+8192,total))
        flips = 1-2*((k[:,None]>>np.arange(len(d)))&1)
        z = (flips@a)/scale
        count[0] += (z>=obs-1.e-12).sum(axis=0)
        count[1] += (z.max(axis=1,keepdims=True)>=obs-1.e-12).sum(axis=0)
    assert np.all(count[1]>=count[0]) and np.all(count[0]>=1)
    return pd.DataFrame(dict(unit=unit,contrast=d.columns,blocks=n,positive=(a>0).sum(axis=0),
                             median=d.median().values,patterns=total,single_count=count[0],
                             max4_count=count[1],single_tail=count[0]/total,max4_tail=count[1]/total))


if __name__=="__main__":
    d = contrasts()
    seasons = d.groupby(d.index//10000).median()
    assert seasons.index.tolist()==[2018,2020,2021]
    d.to_csv("contrast_dates.csv",float_format="%.10g")
    seasons.to_csv("contrast_seasons.csv",float_format="%.10g",index_label="year")
    r = pd.concat([signs(d,"date"),signs(seasons,"season")],ignore_index=True)
    print(r.to_string(index=False))
    r.to_csv("sign_sensitivity.csv",index=False,float_format="%.12g")
    w = pd.read_csv(E/"pinOther_null.csv").query("level==289313")
    assert set(w.order)=={87,100}
    q = pd.read_csv(E/"pairNull_paired.csv").query("cut==.85")
    assert q.offset.nunique()==len(q)
    print("Water",w[["order","translations","disjoint","exceed"]].values.tolist())
    print("NH3",len(q),int((q.gain>=q.gain_target).sum()))
