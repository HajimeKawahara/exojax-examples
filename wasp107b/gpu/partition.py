"""Measure which coordinates change the ranking of the transported Sing et al. states."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from attribution import summary
from forecast import ROOT, read
from increment import decomposition
from observations import Observation, inputs, matched, means, total


def sensitivity(a,b):
    # The derivative of a minimized deviance wrt the data holds the fitted
    # state fixed. Whiten each extraction, then bound the unknown covariance.
    rows = {}
    for gas in ("H2O","CO2","CO","CH4","SO2"):
        key = "no"+gas
        def grad(f,prefix,obs):
            d = f[prefix+"uniform_y"]-f[prefix+key+"_y"]
            e = f[prefix+"uniform_p"][10:12]-f[prefix+key+"_p"][10:12]
            return 2.*np.linalg.norm(obs.white(obs.observe(d))),2.*e/[.005,.02]
        u,x = grad(*a)
        v,y = grad(*b)
        d = summary(*a[:2])["delta_"+key]-summary(*b[:2])["delta_"+key]
        low,mid,high = np.sqrt(np.array([(u-v)**2,u*u+v*v,(u+v)**2])+np.sum((x-y)**2))
        rows[gas] = dict(difference=d,marginal_sd=[u,v],sd_range=[low,mid,high],
                         correlation_for_two_sd=(mid**2-(d/2.)**2)/(2.*u*v))
    return rows


def run():
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    y = np.load(ROOT/"score/released.npy")
    train,fit,fig,public = [read(k) for k in ("pairedMeans/fits.npz","pairedNative/fits.npz",
                                              "singFits/fits.npz","singData/public.npz")]
    rows,measures,report = [],{},{}
    for label,cut in (("reference_",0.),("strict_",.99)):
        bins,cols = matched(g,cut)
        states = {k[len(label):-2]:v for k,v in train.items() if k.startswith(label) and k.endswith("_y")}
        pairs = [("uniform",k) for k in states if k!="uniform"]+[("ATMO","NEMESIS")]
        for law in ("base","formal","broad","ld","correlated"):
            c = total(g,law)
            obs = Observation(y,c,g["wave"],mask=cols)
            low = means(g,c,bins)
            z = decomposition(obs,low,states,pairs)
            report[label+law] = z
        for a,b in pairs:
            def gain(d):
                return .5*sum(d[label+b+x]-d[label+a+x] for x in ("_chi","_penalty"))
            name = a+"-"+b
            t = z["contrasts"][name]["additional"]
            old,new = gain(train),gain(fit)
            scores = [x["contrasts"][name]["additional"]["gain"] for k,x in report.items() if k.startswith(label)]
            row = dict(bins=len(low.data),comparison=name,binned=old,extra=t["gain"],
                       refit=new-old-t["gain"],columns=new,d=t["d"],low=min(scores),high=max(scores))
            rows.append(row)
            if b in ("ATMO","NEMESIS","noCH4","noCO"):
                measures[label+name] = dict(value=t["gain"],unit="nat")
                print(row["bins"],name,np.round(list(row.values())[2:],3),flush=True)
    np.testing.assert_allclose(low.wave,public["wave"][public["strict"]])
    r,s,d = (public[k] for k in ("radius","sigma","detector"))
    fire = Observation(1.e6*r*r,np.diag((2.e6*r*s)**2)+150.**2*np.outer(d,d),
                       public["wave"],mask=public["strict"])
    report["reduction"] = sensitivity((train,"strict_",low),(fig,"singStrict_",fire))
    out.with_name("comparisons.json").write_text(json.dumps(report,indent=2))
    with out.with_name("partition.csv").open("w") as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out.write_text(json.dumps(dict(summary="Binned gain, additional conditional log gain and refit effect. Shared-transit reduction sensitivity is first order only.",metrics=measures)))


def joint(sources):
    """Keep other visits fixed while changing only G395H sampling."""
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    c = total(g,"correlated")
    obs = Observation(np.load(ROOT/"score/released.npy"),c,g["wave"],mask=g["use"])
    low = means(g,c)
    rows,metrics = {},{}
    for source in sources:
        data = read(source+"/fits.npz")
        name = "profiles" if source=="sulfurJoint" else "visits"
        info = json.loads((ROOT/source/(name+".json")).read_text())
        for group in sorted({k.rsplit("_",1)[0] for k in info}):
            keys = [k for k in info if k.rsplit("_",1)[0]==group]
            key = min(keys,key=lambda k:info[k]["cost"])
            a = info[key]
            y = data[key+"_y"][:len(c)]
            q = np.sum(low.residual(y)**2)
            r = np.sum(obs.residual(y)**2)
            assert r>=q and group.split("_")[0] in ("columns","means")
            visits = a.get("visits",a.get("chi"))
            raw = group.startswith("columns")
            np.testing.assert_allclose(r if raw else q,visits["G395H"],atol=1.e-5)
            rest = a["cost"]-visits["G395H"]
            tag = source+"_"+group
            rows[tag] = dict(key=key,means=q,extra=r-q,columns=r,rest=rest,
                             total_low=q+rest,total_high=r+rest)
            metrics[tag] = dict(value=r-q,unit="chi2")
            print(tag,np.round([r-q,q+rest,r+rest],3),flush=True)
    out.with_name("joint.json").write_text(json.dumps(rows,indent=2))
    out.write_text(json.dumps(dict(summary="Extra G395H deviance at fixed joint optima. Other visits and scale constraints enter once.",
                                   metrics=metrics)))


if __name__=="__main__":
    joint(sys.argv[1:]) if len(sys.argv)>1 else run()
