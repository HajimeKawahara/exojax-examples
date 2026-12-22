"""Compare detected torch peaks with strengths predicted by the five-level test."""

from pathlib import Path
import re

import numpy as np
import pandas as pd

from r22_links import FAMILY,lines


def observed():
    raw = Path("data/S0022285206000646-mmc1.txt").read_text().splitlines()
    data = []
    for row in raw:
        x,err,y,tag = re.fullmatch(r"\s*([\d.]+)\((\d+)\)\s*([.\d]+)\s*(.*)",row).groups()
        data.append((float(x),int(err),float(y),tag[:1].isdigit(),tag))
    d = pd.DataFrame(data,columns=["peak","code","height","water","id"])
    return d.groupby("peak",as_index=False).agg(
        height=("height","first"),code=("code","first"),water=("water","all"),
        labels=("water","sum"),identification=("id","first"))


def predict(a,x,power,width):
    # Spectral power of optically thin LTE emission, up to a block scale.
    order = np.argsort(x)
    nu = x[order]
    lo,hi = (np.searchsorted(nu,a+v) for v in (-.22,.22))
    for c,j,k in zip(a,lo,hi):
        idx = order[j:k]
        dx = x[idx]-c
        p = power[idx]*np.exp(-.5*(dx/width)**2)
        total = p.sum()
        if not total:
            yield (0.,np.nan,0.,0)
            continue
        i = np.argmax(p)
        yield total,dx[i],p[i]/total,idx[i]


def compare(d,obs):
    target = d.u.isin(FAMILY)&(d.el<11000)&(d.n>=2)&(d.err<.01)
    line = d[target&(d.g*d.A*d.nu*np.exp(-1.438776877*d.eu/3000)>200)]
    test = pd.concat([line[["u","l",k]].rename(columns={k:"nu"}).assign(at=k)
                      for k in ["reference","proposed"]])
    dist = abs(obs.peak.values[:,None]-test.nu.values)
    ctrl = obs[obs.water&(obs.height>0)&(dist.min(1)>1.)]
    loc = np.argmin(dist,axis=0)
    test = test.reset_index(drop=True).join(obs.iloc[loc].reset_index(drop=True))
    test["distance"] = test.peak-test.nu
    a = np.r_[ctrl.peak,test.nu,test.peak]
    n,m = len(ctrl),len(test)
    for temp in (2700,3000,3300):
        w = (d.g*d.A*d.nu*np.exp(-1.438776877*d.eu/temp)).values
        for width in (.02,.03,.04):
            for label in ("reference","proposed"):
                y,offset,frac,idx = np.array(list(predict(a,d[label].values,w,width))).T
                # Select calibration peaks without using the test heights.
                secure = (d.n.values>=2)&(d.err.values<.01)
                good = (frac[:n]>.4)&(abs(offset[:n])<.018)&secure[idx[:n].astype(int)]
                assert good.sum()>=20
                ratio = (ctrl.height.values/y[:n])[good]
                low,scale,high = np.quantile(ratio,[.16,.5,.84])
                f = test.copy()
                f["model"],f["temp"],f["sigma"] = label,temp,width
                f["controls"],f["bias"] = len(ratio),np.median(offset[:n][good])
                f["pred_center"] = y[n:n+m]*scale
                f["pred_peak"] = y[n+m:]*scale
                f["lo"],f["hi"] = y[n+m:]*low,y[n+m:]*high
                f["dominant"] = d.u.values[idx[n+m:].astype(int)]
                f["fraction"] = frac[n+m:]
                yield f


if __name__=="__main__":
    obs = observed()
    tables = []
    for b in [27,32,43,44,45,46]:
        part = obs[obs.peak.between(b*100+1,b*100+99)]
        tables.extend(compare(lines(b),part))
    result = pd.concat(tables,ignore_index=True)
    result.to_csv("r22_torch.csv",index=False,float_format="%.12g")
