"""Tabulate the common-prior results and the quality of their replication."""
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from forecast import ROOT, read


def run():
    out = Path(os.environ["MCEG_RESULT"])
    odds = json.loads((ROOT/"odds/comparison.json").read_text())
    names = list(odds)
    assert names[-1]=="balanceAllUniform" and len(names)==4
    draws = {k:read(k+"/posterior.npz") for k in names}
    rows = []
    for floor in (-12,-9):
        record = [odds[k][str(floor)] for k in names]
        for i,key in enumerate(draws[names[-1]]["labels"]):
            mass,ess = [],[]
            for k,r in zip(names,record):
                a = draws[k]
                assert a["labels"][i]==key
                x = a["points"]
                use = np.min(x[:,a["gas"]],axis=1)>=floor
                lw = a["log_weights"][use,i]
                w = np.exp(lw-logsumexp(lw))
                np.testing.assert_allclose(1./(w@w),r["models"]["uniform"][key]["ess"])
                ch4 = x[use,6]
                selected = w[(ch4>=-6.29)&(ch4<=-5.96)]
                mass.append(selected.sum())
                ess.append(selected.sum()**2/(selected@selected))
            for gas in ("CO","CH4"):
                stats = [[r["models"][k][key] for k in ("uniform","no"+gas)] for r in record]
                bf = [r["log_bf"][gas][key] for r in record]
                low = min(x["ess"] for pair in stats[:-1] for x in pair)
                high = max(x["max_weight"] for pair in stats[:-1] for x in pair)
                rows.append(dict(data=key,floor=floor,gas=gas,log_bf=bf[-1],run_min=min(bf[:-1]),
                    run_max=max(bf[:-1]),min_ess=low,max_weight=high,
                    replicated=low>=100 and high<.1 and np.ptp(bf[:-1])<.5,
                    pooled_min_ess=min(x["ess"] for x in stats[-1]),
                    pooled_max_weight=max(x["max_weight"] for x in stats[-1]),
                    methane_mass=mass[-1],mass_min=min(mass[:-1]),mass_max=max(mass[:-1]),
                    mass_ess=ess[-1],min_mass_ess=min(ess[:-1])))
    with out.with_name("odds.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    primary = [r for r in rows if r["floor"]==-12 and r["data"] in ("means","native","FIREFLy")]
    out.write_text(json.dumps(dict(summary="Numerical quality by atmosphere and observation. The methane interval spans three published central values.",
        metrics=dict(primary=dict(value=sum(bool(r["replicated"]) for r in primary),unit="comparisons out of six")))))


if __name__=="__main__":
    run()
