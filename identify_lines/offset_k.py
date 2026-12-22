"""Check K-band offsets selected on other stars against resolved A/B data."""

import pandas as pd

from offset_test import E,check,data,read_order

SAMPLES = {76:["dualHot76","rrHot76","esoExtent"],
           77:["dualHot77","rrHot77","esoExtent"],
           78:["dualHot78","rrHot78"],
           79:["dualLabK79","rrLabK79","esoHotNH79","nearMask79","rowCut79"]}


def measure():
    peaks = pd.read_csv(E/"shared_peaks.csv").dropna(subset="p_search")
    for row in peaks[peaks.order.isin(SAMPLES)].itertuples():
        m,t = row.order,row.target
        spins = {c:read_order(c,m)[-2] for c in "AB"}
        for name in SAMPLES[m]:
            points = data(name,t)
            assert len(points)
            for (_,c),z in points.groupby(["file","component"]):
                for r in check(z.sort_values("v"),spins[c],row.v):
                    yield dict(order=m,target=t,offset=row.v,sign=1 if row.signed>0 else -1,
                               sample=name,**r)


if __name__=="__main__":
    d = pd.DataFrame(measure())
    d.to_csv("offset_k.csv",index=False,float_format="%.9g")
    print(d.query("location=='peak' and conditional").groupby(["target","sample"]).area.median())
