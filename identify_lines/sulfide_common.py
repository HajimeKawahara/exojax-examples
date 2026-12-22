"""Bound the water strength changes needed to imitate an H2S line group."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

E = Path("mceg/evidence")
SAMPLES = {86:["rr","std","dual","eso"],90:["rr","std","dual"],92:["rr","eso"]}


def strengths():
    a = pd.concat([pd.read_csv(E/f"sMesh{m}_lines.csv").query("mode==True")
                   .sort_values("S").assign(order=m,slot=np.arange(6)) for m in SAMPLES])
    b = pd.concat([pd.read_csv(p) for p in sorted(Path("data").glob("bt2*.dat"))])
    a = a.merge(b,how="left",validate="1:1")
    ids = pd.read_csv(E/"ucl.csv",index_col="level").ucl
    a["uid"],a["lid"] = a.u.map(ids),a.l.map(ids)
    c = pd.read_csv("data/1H2-16O__UCLH2O296.trans.bz2",sep=r"\s+",
                    names=["uid","lid","A_ucl","reference"])
    a = a.merge(c,how="left",validate="1:1")
    a["BT2"] = a.bt2_A/a.A-1.
    a["UCL"] = a.A_ucl/a.A-1.
    return a


def moments(m,src,cut):
    name = f"{src}Gram{m}"
    d = pd.read_csv(E/f"{name}_profiles.csv")
    if src=="dual":
        d = d[d.tag=="rrSlit"]
    if src=="eso":
        d = d.query("power==60000 and method=='dual'").copy()
        d["civil"] = d.frame.astype(str)+d.component
    elif src=="dual":
        d["civil"] = d.file
    d = d[(d.central>=2)&(d.cut==cut)]
    # Average each IGRINS date once. The dual and CRIRES+ tests are per trace.
    z = d.groupby("civil").mean(numeric_only=True)
    a = np.array([[z[f"g{min(i,j)}{max(i,j)}"] for j in range(8)] for i in range(8)]).transpose(2,0,1)
    return a


def compare(m,d,cut):
    train = moments(m,"rr",cut)
    if not len(train):
        return
    # Only D and the water responses enter this objective. The residual
    # occupies row zero and is withheld until the coefficients are frozen.
    gram = train.mean(axis=0)[1:,1:]
    e,v = np.linalg.eigh(gram)
    assert e[0]>-1.e-7*e[-1]
    a = np.sqrt(np.maximum(e,0.))[:,None]*v.T
    assert list(d.slot)==list(range(6))
    choices = dict(unchanged=np.zeros(6),BT2=d.BT2.fillna(0.).values,UCL=d.UCL.fillna(0.).values)
    for limit in [.03,.1,.3,1.]:
        fit = lsq_linear(a[:,1:],-a[:,0],bounds=(-10*limit,10*limit),method="bvls",tol=1.e-12)
        assert fit.success
        choices[f"bound{round(limit*100)}"] = .1*fit.x
    for src in SAMPLES[m]:
        g = moments(m,src,cut)
        if not len(g):
            continue
        for key,y in choices.items():
            x = np.r_[0.,1.,10*y]
            norm = (g@x)@x
            # Gain of including H2S versus omitting it and changing water.
            keep = norm-2*(g[:,0]@x)
            yield dict(order=m,cut=cut,sample=src,choice=key,n=len(g),wins=sum(keep>0.),
                       fraction=norm.sum()/g[:,1,1].sum(),median=np.median(keep),mean=keep.mean(),
                       **{f"d{i}":k for i,k in enumerate(y)})


if __name__=="__main__":
    info = strengths()
    info.to_csv("sulfide_water.csv",index=False,float_format="%.11g")
    rows = [r for m,d in info.groupby("order") for cut in (.65,.85,.95) for r in compare(m,d,cut)]
    out = pd.DataFrame(rows)
    out.to_csv("sulfide_common.csv",index=False,float_format="%.9g")
    print(out.query("sample=='rr' and cut==.85").round(4).to_string(index=False))
