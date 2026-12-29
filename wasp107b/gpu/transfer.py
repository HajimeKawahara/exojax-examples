"""Compare the predictive transfer of two G395H samplings without learning new gas abundances."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.stats import chi2

from forecast import read, ROOT
from increment import comparison
from pairs import PRIMARY, sample, power
from transport import remove, kernels, continuum
from visits import rebin, BANDS

KEYS = ("uniform","COcap","CH4step","CH4sector","noCO","noCH4")
SCORE = {"SOSS":"visitSOSS","MIRI":"visitArchive","F322W2":"visitArchive","F444W":"visitArchive"}


def tables(band):
    job = SCORE[band]
    report = json.loads((ROOT/job/"scores.json").read_text())[band]
    data = read(job+"/released.npz")
    for key,row in report.items():
        prefix = band+"_"+key+"_"
        if prefix+"edges" in data:
            yield key,row["result"],tuple(data[prefix+k] for k in ("edges","depth","error"))


def assess(band,edges,y,sigma,table):
    names = list(table["names"])
    modes = table["modes"]
    n = len(y)
    forecasts = rebin(table,edges)
    r = (y[:,None,None]-forecasts).reshape(n,-1)
    results = {"trend":{},"level":{}}
    for law,c in kernels(sigma).items():
        l = cholesky(c,lower=True)
        white = lambda z:solve_triangular(l,z,lower=True)
        data = white(r)
        for label,rows in results.items():
            x = white(continuum(edges.mean(0),BANDS[band][2] if label=="trend" else 0))
            df = n-x.shape[1]
            a = remove(x,data).reshape(n,len(names),len(modes))
            for i,mode in enumerate(modes):
                residual = dict(zip(names,a[:,:,i].T))
                q = {k:v@v for k,v in residual.items()}
                tail = {k:2.*min(chi2.sf(v,df),chi2.cdf(v,df)) for k,v in q.items()}
                def compare(u,v):
                    return comparison(np.sum((residual[u]-residual[v])**2),.5*(q[v]-q[u]))
                paired = {k:compare("full_"+k,k) for k in KEYS}
                paired["sulfur"] = compare("full_sulfurNative","full_sulfurMeans")
                for k in ("uniform","ATMO","NEMESIS"):
                    paired["Fig2_"+k] = compare("full_uniform","Fig2_"+k)
                contrasts = {k:compare(*pair) for k,pair in PRIMARY.items()}
                rows[law+"_"+mode] = dict(df=df,q=q,p=tail,paired=paired,witness=contrasts)
    return results


def aggregate(rows,seed):
    rng = np.random.default_rng(seed)
    g395 = json.loads((ROOT/"witness/points.json").read_text())["correlated"]
    upper = json.loads((ROOT/"oracle/power.json").read_text())
    groups = {}
    for label in ("trend","level"):
        common = {k:tables[label] for k,tables in rows.items()}
        base = {k:next(iter(v.values())) for k,v in common.items()}
        def gain(which,name):
            return sum(v[which][name]["gain"] for v in base.values())
        paired = {}
        for name in (*KEYS,"sulfur","Fig2_uniform","Fig2_ATMO","Fig2_NEMESIS"):
            x = [[v["paired"][name]["gain"] for v in vs.values()] for vs in common.values()]
            paired[name] = dict(gain=gain("paired",name),range=[sum(map(op,x)) for op in (min,max)])
        witnesses = {}
        for gas,pair in PRIMARY.items():
            init = g395["pairs"][gas]
            limit = upper[gas]["-".join(pair)]["envelope"]
            d2 = init["d"]**2+sum(v["witness"][gas]["d"]**2 for v in base.values())
            best = np.sqrt(limit**2+sum(max(v["witness"][gas]["d"]**2 for v in modes.values())
                                         for modes in common.values()))
            nominal = comparison(d2,init["gain"]+gain("witness",gas))
            usable = {k:min(v["p"][p] for p in pair) for k,v in base.items()}
            possible = {k:max(min(v["p"][p] for p in pair) for v in modes.values())
                        for k,modes in common.items()}
            witnesses[gas] = dict(nominal=nominal,mc=sample(np.sqrt(d2),.01,250000,rng),
                favorable=best,upper=power(best),upper_mc=sample(best,.01,250000,rng),
                min_p=usable,best_min_p=possible)
        groups[label] = dict(paired=paired,witness=witnesses)
    return groups


def run():
    out = Path(os.environ["MCEG_RESULT"])
    report,primary,parsed = {},{},{}
    for band in BANDS:
        models = read("reg"+band+"/predictions.npz")
        for key,status,data in tables(band):
            result = assess(band,*data,models)
            report[band+"_"+key] = result
            if key=="primary":
                parsed[band] = result
                if status!="invalid":
                    primary[band] = result
            example = next(iter(result["trend"].values()))
            print(band,key,status,example["paired"]["uniform"],flush=True)
    joint = aggregate(primary,1074831)
    out.with_name("transfer.json").write_text(json.dumps(dict(bands=list(primary),joint=joint,
                all_read=aggregate(parsed,1074832),visits=report)))
    out.write_text(json.dumps(dict(summary="Paired G395H forecasts on independent visits. Check absolute fits before interpreting the gains or power.",
                  metrics={k:dict(value=v["gain"],unit="nat") for k,v in joint["trend"]["paired"].items()})))


if __name__=="__main__":
    run()
