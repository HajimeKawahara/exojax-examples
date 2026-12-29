"""Reconcile omission tests, guarded predictions, masks and model dependence."""
import csv
import json
import os
from pathlib import Path

import numpy as np

from forecast import ROOT, read

KEYS = ("noH2O","noCO2","noCO","noCH4","noSO2","noNH3","noH2S","clear")


def result(path):
    return json.loads((ROOT/path).read_text())


def gather():
    for folder in ("pairedMeans","pairedNative","singFits","atmospheres","temperature","errors","stellar"):
        d = read(folder+"/fits.npz")
        for k in d:
            if k.endswith("_status"):
                assert int(d[k])>0,(folder,k)
            if not k.endswith("_uniform_p"):
                continue
            prefix = k[:-9]
            def cost(name):
                return float(d[prefix+name+"_chi"]+d[prefix+name+"_penalty"])
            q = cost("uniform")
            values = {name:cost(name)-q for name in KEYS if prefix+name+"_chi" in d}
            yield dict(job=folder,case=prefix[:-1],base=q,**values)


def analyze(tag):
    f = {"All":"foldAll","Means":"cvBinned","Native":"cvNative"}[tag]
    data = read(f+"/blocks.npz")
    metrics = result(f+"/result.json")["metrics"]
    if tag=="Means":
        prior = result("blockIsoMeans/result.json")["metrics"]
        for k,v in metrics.items():
            np.testing.assert_allclose(v["value"],prior[k]["value"],atol=.005,rtol=1.e-4)
    ref = read("iso"+tag+"/fits.npz")
    test = result("component"+tag+"/tests.json") if tag!="All" else None
    def cost(key):
        return ref[key+"_chi"]+ref[key+"_penalty"]
    assert np.all(data["uniform_status"]>0)
    for key in KEYS:
        assert np.all(data[key+"_status"]>0)
        delta = data["uniform"][:,1:]-data[key][:,1:]
        se = delta.std(0,ddof=1)*np.sqrt(len(delta))
        gain,plug = delta.sum(0)
        np.testing.assert_allclose([gain,se[0]],[metrics[k]["value"] for k in (key,key+"_SE")],atol=1.e-6)
        top = delta[:,0].argmax()
        margin = gain-2.*se[0]
        row = dict(data=tag,omission=key,chi=cost(key)-cost("uniform"),gain=gain,se=se[0],
                   plug_in=plug,plug_in_se=se[1],margin=margin,positive=int((delta[:,0]>0.).sum()),
                   n=len(delta),largest=delta[top,0],start_um=2.87+.04*data[key][top,0],
                   remaining=gain-delta[top,0])
        if test:
            t = test[key[2:] if key!="clear" else "cloud"]
            np.testing.assert_allclose(t["improvement"],row["chi"])
            row.update(holm_hi=t["holm_hi"],both=bool(margin>0. and t["holm_hi"]<=.01))
        print(tag,key,*(round(row[k],3) for k in ("chi","gain","se","margin","remaining")),row.get("both"),flush=True)
        yield row


def run():
    out = Path(os.environ["MCEG_RESULT"])
    rows = [row for tag in ("Means","Native","All") for row in analyze(tag)]
    for name,values in (("components",rows),("variants",list(gather()))):
        with out.with_name(name+".csv").open("w") as f:
            writer = csv.DictWriter(f,list(values[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
    metrics = {r["data"]+"_"+r["omission"]:dict(value=r["margin"],unit="nat above two SE") for r in rows}
    out.write_text(json.dumps(dict(summary="Verified per-block scores and combined the two diagnostic criteria. Inspect sensitivity before interpreting.",metrics=metrics)))


if __name__=="__main__":
    run()
