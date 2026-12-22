"""Check the two apertures on comparison orders and estimate their velocities."""

import numpy as np
import pandas as pd

from rr_register import CHECK,register
from spring_slit import slit


def identify(tag):
    log,data = slit(tag,CHECK)
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    rows = []
    for m in CHECK:
        for r,spec in zip(log.itertuples(),data[m]):
            rows.extend(register(spec,r,m,guard))
        print(tag,m,len(rows),flush=True)
    scores = pd.DataFrame(rows)
    key = ["file","civil","method"]
    z = scores.pivot(index=key+["order"],columns="candidate",values=["cost","rv"])
    d = pd.DataFrame(dict(ratio=z.cost.B/z.cost.A,rvA=z.rv.A,rvB=z.rv.B))
    f = d.groupby(key).median()
    f["A_better"] = (d.ratio>1).groupby(key).sum()
    f["orders"] = d.groupby(key).size()
    f.to_csv(tag+"_templates.csv",float_format="%.10g")
    scores.to_csv(tag+"_registration.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    for tag in ("rrSlit","rrPin"):
        identify(tag)
