"""Measure the predicted share of blended peaks in the 3000 K line list."""

import numpy as np
import pandas as pd

from r22_links import lines
from r22_torch import observed,predict


def compare(b,tests,peaks):
    d = lines(b).merge(tests[["u","l","old","new"]],on=["u","l"],how="left",validate="1:1")
    sel = d.new.notna().to_numpy()
    assert sel.sum()==len(tests)
    idx = np.flatnonzero(sel)
    obs = peaks[peaks.peak.between(100*b+1,100*b+99)]
    distance = abs(obs.peak.values[:,None]-np.r_[d.old[sel],d.new[sel]])
    ctrl = obs[obs.water&(obs.height>0)&(distance.min(1)>1.)]
    test = pd.concat([d.loc[sel,["u","l",k]].rename(columns={k:"line"}).assign(at=k)
                      for k in ("old","new")],ignore_index=True)
    test = test.join(obs.iloc[np.argmin(distance,axis=0)].reset_index(drop=True))
    test["offset"] = test.peak-test.line
    ids = np.tile(idx,2)
    x = np.r_[ctrl.peak,test.peak]
    n = len(ctrl)
    secure = (d.n>=2)&(d.err<.01)
    for temp in (2700,3000,3300):
        weight = (d.g*d.A*d.nu*np.exp(-1.438776877*d.eu/temp)).values
        for width in (.02,.03,.04):
            # No test line enters the calibration or the background estimate.
            freq = d.reference.to_numpy()
            y,delta,frac,j = np.array(list(predict(x,freq,weight*(~sel),width))).T
            use = (frac[:n]>.4)&(abs(delta[:n])<.018)&secure.to_numpy()[j[:n].astype(int)]
            assert use.sum()>=20
            ratios = (ctrl.height.to_numpy()[use]/y[:n][use])
            scale = np.median(ratios)
            a = test.copy()
            a["controls"],a["temp"],a["width"] = len(ratios),temp,width
            a["other"] = y[n:]*scale
            a["competitor"] = d.u.to_numpy()[j[n:].astype(int)]
            a["isolated"] = weight[ids]*scale
            for k in ("old","new"):
                v = (a.peak.to_numpy()-d[k].values[ids])/width
                a[k] = a.other+a.isolated*np.exp(-.5*v**2)
            a["share"] = 1.-a.other/a.new.clip(lower=1.e-12)
            yield a


if __name__=="__main__":
    terms = pd.concat(pd.read_csv(f"mceg/evidence/term{k}.csv") for k in ("Far","Mid"))
    obs = observed()
    d = pd.concat(t for b,f in terms[terms.block>=27].groupby("block") for t in compare(b,f,obs))
    d.to_csv("term_torch.csv",index=False,float_format="%.11g")
