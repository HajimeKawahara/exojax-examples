"""Check if two orthogonal parts of the isotope contrast agree."""
import csv
import json
import os
from pathlib import Path
import re

import numpy as np

from detail import digest, U
from fixed_windows import run
from methods.split_consistency.agreement import disagreement

assert digest(U/"depot/methods/split_consistency/agreement.py")=="4974fd21ac54bdb82f8cfc3a7776f231d91640dfa0e0957b29195509d7d2396f"


def compare():
    out = Path(os.environ["MCEG_RESULT"])
    ref = json.loads((U/"uIsotopePieces/partition.json").read_text())
    q = json.loads((U/"uIsoWindows/windows.json").read_text())
    groups = {}
    for j,key in enumerate(ref["names"]):
        job,label = key.split("/")
        view,tag,_ = re.split(r"((?:both|CO2|CO)@[\d.]+)$",label)
        rows = json.loads((U/job/"scores.json").read_text())
        cost,t = min((row["cost"],k) for k,row in rows.items() if k[:-4]==label)
        groups.setdefault(view,{}).setdefault(tag,[]).append((cost,j,job+"/"+t))

    keys = {}
    for view,d in groups.items():
        for tag,options in d.items():
            if tag=="both@1":
                continue
            (_,a,left),(_,b,right) = min(d["both@1"]),min(options)
            keys[left+","+right] = view,tag,a,b,q["names"].index(left),q["names"].index(right)
    assert len(keys)==31
    run("-",*keys,major=True,carbon=True,pairs=True)
    ds = json.loads(out.with_name("windows.json").read_text())
    table = []
    for j,pair in enumerate(ds["names"]):
        view,tag,a,b,i,k = keys[pair]
        for axis in ("means","extra"):
            np.testing.assert_allclose(ds[axis][j],ref[axis]["distance"][a][b],atol=1.e-7)
            np.testing.assert_allclose([q[axis][i],q[axis][k]],[ref[axis]["q"][n] for n in (a,b)],
                                       rtol=0.,atol=1.e-6)
        total = ds["extra"][j]
        gain = q["extra"][i]-q["extra"][k]
        for window,parts in ds["windows"].items():
            for order,item in parts.items():
                values = q["windows"][window][order]["q"]
                part = values[i]-values[k]
                d = item["q"][j]
                info = np.array([d,total-d])
                score = .5*(np.array([part,gain-part])+info)
                assert min(info)>0.
                args = [[d]],[score[0]],[[total-d]],[score[1]]
                test = disagreement(*args)
                estimates = score/info
                if test.dof:
                    z = (estimates[0]-estimates[1])/np.sqrt(sum(1./info))
                    np.testing.assert_allclose(z*z,test.chi2,atol=1.e-8)
                else:
                    z = None
                second = disagreement(*args,overlap=1.e-4)
                table.append(dict(view=view,change=tag,window=window,order=order,
                    means=ds["means"][j],detail=total,fraction=d/total,gain=gain,local=part,
                    inside=estimates[0],outside=estimates[1],z=z,dof=test.dof,
                    stricter=second.dof,models=pair))
    with out.with_name("agreement.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    out.write_text(json.dumps(dict(summary="31 isotope comparisons with five conditional windows in two orders. Positive z favors a larger coefficient in the window.")))


if __name__=="__main__":
    compare()
