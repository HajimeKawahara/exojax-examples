"""Separate coverage, reduction, weighting, instrument response and native sampling."""
import csv
from itertools import permutations
import json
import os
from pathlib import Path

import numpy as np

from forecast import read

GASES = ("H2O","CO2","CO","CH4","SO2","NH3","H2S")


def summary(data,prefix=""):
    def score(tag):
        k = prefix+tag
        return float(data[k+"_chi"]+data[k+"_penalty"])
    p = data[prefix+"uniform_p"]
    cost = score("uniform")
    row = dict(chi2=cost,T=p[1],log_cloud=p[2],**dict(zip(GASES,p[3:10])),
               log_CO_CO2=p[5]-p[4],log_CH4_H2O=p[6]-p[3])
    for key in (*("no"+k for k in GASES),"clear","color","COcap","CH4step","CH4sector","ATMO","NEMESIS"):
        if prefix+key+"_chi" in data:
            row["delta_"+key] = score(key)-cost
    row["status"] = int(data[prefix+"uniform_status"])
    return row


def run():
    dest = Path(os.environ["MCEG_RESULT"])
    sing = read("singFits/fits.npz")
    values = {"Fig2":summary(sing,"sing_"),"Fig2_357":summary(sing,"singStrict_"),
              "Fig2_smooth":summary(sing,"singSmooth_"),"Fig2_radius":summary(sing,"singRadius_")}
    for key,name in (("pairedMeans","bins"),("pairedNative","columns")):
        data = read(key+"/fits.npz")
        values[name] = summary(data,"reference_")
        values[name+"_strict"] = summary(data,"strict_")
    values["all"] = summary(read("isoAll/fits.npz"))
    coverage = read("coverage/fits.npz")
    for tag in coverage:
        if tag.endswith("_uniform_p"):
            values[tag[:-10]] = summary(coverage,tag[:-9])
    with dest.with_name("comparison.csv").open("w") as f:
        columns = sorted(set().union(*values.values()))
        table = csv.DictWriter(f,["case",*columns])
        table.writeheader()
        for name,row in values.items():
            table.writerow(dict(case=name,**row))
    rows = {}
    for metric in ("T","H2O","CO2","CO","CH4","SO2","log_CO_CO2","log_CH4_H2O",
                   "delta_noCO","delta_noCH4","delta_noSO2"):
        def get(key):
            return values[key][metric]
        def cross(bits):
            return get("cross"+"".join(map(str,bits)))
        paths = []
        for order in permutations(range(3)):
            bits = [0]*3
            steps = np.zeros(3)
            for j in order:
                before = cross(bits)
                bits[j] = 1
                steps[j] = cross(bits)-before
            paths.append(steps)
        eff = np.mean(paths,axis=0)
        effects = dict(restrict_Fig2=get("Fig2_357")-get("Fig2"),
            depths=eff[0],covariance=eff[1],response=eff[2],
            optimization=(cross([0,0,0])-get("Fig2_357"))+(get("bins_strict")-cross([1,1,1])),
            extend_ExoSpec=get("bins")-get("bins_strict"),native=get("columns")-get("bins"),
            unmatched=get("all")-get("columns"))
        np.testing.assert_allclose(sum(effects.values()),get("all")-get("Fig2"),atol=1.e-7)
        rows[metric] = dict(start=get("Fig2"),effects=effects,end=get("all"),
                    strict_native=get("columns_strict")-get("bins_strict"),
                    path_range=np.percentile(paths,[0,100],axis=0).tolist())
        print(metric,round(get("Fig2"),3),np.round(list(effects.values()),3),round(get("all"),3))
    dest.with_name("attribution.json").write_text(json.dumps(rows,indent=2))
    dest.write_text(json.dumps(dict(summary="Paired sampling changes and 357-bin reduction differences over all six orders. Descriptive only.",
        metrics={k:dict(value=v["effects"]["native"],unit="chi2" if k.startswith("delta") else "K" if k=="T" else "dex")
                          for k,v in rows.items()})))


if __name__=="__main__":
    run()
