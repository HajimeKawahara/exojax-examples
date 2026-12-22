"""Compare simultaneous residuals at the two ends of the NH3 orders."""

from pathlib import Path

import numpy as np
import pandas as pd

E = Path("mceg/evidence")
TAGS = ("Lab","Std","Smooth")
V = np.arange(-48.,49.,2.)


def sample(g):
    # Evaluate the residual to the same input spectrum after each order's
    # instrumental response. Do not bridge detector gaps or extrapolate.
    v = g.v.to_numpy()
    j = np.searchsorted(v,V).clip(1,len(v)-1)
    tr = g.tr.to_numpy()
    ok = (v[j]-v[j-1]<3.)&(v[0]<=V)&(V<=v[-1])
    return np.interp(V,v,g.residual),np.where(ok,np.minimum(tr[j-1],tr[j]),0.)


def main():
    f,metrics = {},[]
    for tag in TAGS:
        for m in [81,82]:
            name = "rr"+tag+str(m)
            d = pd.read_csv(E/(name+"_profiles.csv"))
            for file,g in d.groupby("file"):
                f[file,m,tag] = sample(g)
            z = pd.read_csv(E/(name+"_scores.csv")).query("scale==1")
            z = z.pivot(index=["file","civil","component","order","cut"],columns="proposal",
                        values="projected").reset_index()
            metrics.append(z.assign(tag=tag))
    rows = []
    for (file,cut),g in pd.concat(metrics).groupby(["file","cut"]):
        a = g.set_index(["tag","order"])
        assert len(a)==6
        keep = np.minimum.reduce([f[file,t,k][1] for k,t in a.index])>=cut
        for tag in TAGS:
            d = a.loc[tag]
            change = (f[file,81,tag][0]-f[file,82,tag][0])[keep]
            row = dict(file=file,civil=d.civil.iloc[0],component=d.component.iloc[0],
                       tag=tag,cut=cut,samples=len(change))
            if len(change)>=8:
                row.update(rms=np.sqrt(np.mean(change**2)),scatter=np.std(change))
            for m in [81,82]:
                for k in ("lab","lab_pair","lab_others","position","strength","branches"):
                    row[k+str(m)] = d.at[m,k]
            rows.append(row)
    z = pd.DataFrame(rows)
    z.to_csv("lab_overlap.csv",index=False,float_format="%.9g")
    # A visit can contain multiple traces from the same raw exposures.
    daily = z.drop(columns=["file","component"]).groupby(["tag","cut","civil"]).median()
    daily.to_csv("lab_days.csv",float_format="%.9g")


if __name__=="__main__":
    main()
