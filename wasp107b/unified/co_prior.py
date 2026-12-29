"""Prior sensitivity of the matched CO increment on existing posterior draws."""
import csv
import json
import os
from pathlib import Path

import numpy as np

from level_weights import estimate, summarize
from marginal import G_VIEWS, TEMPS
from odds_table import compare, read, supported, U
from strata import CAP, pattern


def restrictions(p,model):
    x,t = p[:,5],p[:,1]
    low,high = -12.,CAP[2]
    assert low<=x.min()<=x.max()<=high and set(t).issubset(TEMPS)
    yield "base",x<=high,0.
    yield "central",(t>=450)&(t<=580),np.log(len(TEMPS)/5.)
    for temp in (480,510,545):
        yield str(temp),t==temp,np.log(len(TEMPS))
    label = "base" if model=="weak" else "CO-"+model+"-4-30"
    scale = pattern(np.asarray([10.,100.])*1.e-6,label)[2]
    for ref,z in zip(("maximum","10ub","100ub"),[1.,*scale]):
        limit = min(high,-2.-np.log10(z))
        yield ref,x<=limit,np.log((high-low)/(limit-low))


def collect(tag,seed):
    uniform = tag=="CS"
    src = "uInst"+seed+"Ref" if uniform else "uGradient"+tag+seed+"Ref"
    record = read(src,"reference")
    job = "uLevelWeights"+tag
    new = read(job,"checks")[src]
    indices = [record["labels"].index(v+"/joint")for v in G_VIEWS] if uniform else list(range(5))
    names = list(G_VIEWS)+([] if uniform else ["dropG395H"])
    with np.load(U/src/"draws.npz") as f,np.load(U/job/"weights.npz") as g:
        p,pi = f["p"],f["pi"][f["take"]]
        old = np.column_stack([record[k] for k in ("log_z","ess","peak","error")])[indices]
        dense = np.array(new["table"])[indices]
        masses = [f["lw"][:,indices]+old[:,0],g[src][:,indices]+dense[:,0]]
    values,tests = {},{}
    for key,use,adjust in restrictions(p,record["model"]):
        assert use.any()
        q = pi[use]
        for n,(mass,gold) in enumerate(zip(masses,(old,dense))):
            m,cov = estimate(mass[use]+adjust+np.log(q[:,None]),q)
            s = summarize(m)
            table = np.column_stack([s.log_z,s.ess,s.peak,np.sqrt(cov.diagonal())])
            flags = [bool(supported(r)) for r in table]
            if key=="base":
                np.testing.assert_allclose(table,gold,rtol=1.e-7,atol=1.e-6)
            if not n:
                first,valid = table[:,0],flags
        delta = np.max(abs(first-table[:,0]))
        assert valid==flags and delta<1.e-5
        tests[key] = [int(use.sum()),adjust,delta,flags]
        for name,row in zip(names,table):
            values[key+"/"+name] = row.tolist()
    return src,values,tests


def run():
    out = Path(os.environ["MCEG_RESULT"])
    groups,checks,details = {},{},[]
    for tag in ("Deep","Upper","CS"):
        groups[tag] = {}
        for seed in "AB":
            src,values,audit = collect(tag,seed)
            checks[src] = audit
            groups[tag][src] = values
            for k,v in values.items():
                details.append(dict(source=src,view=k,log_z=v[0],ess=v[1],peak=v[2],error=v[3],ok=supported(v)))
    old = {}
    with (U/"uGradAll/comparison.csv").open() as f:
        for r in csv.DictReader(f):
            old[(r["view"].removeprefix("CO/"),r["relative_to"].removeprefix("CO/"))] = r
    table = []
    for a,b in (("Deep","Upper"),("Deep","CS"),("Upper","CS")):
        for cut in next(iter(checks.values())):
            def label(v):
                return cut+"/"+v if v else ""
            pairs = [(v,"") for v in G_VIEWS]+[("native","means")]
            if b=="Upper":
                pairs += [(v,"dropG395H") for v in G_VIEWS]
            views = [(label(v),label(w)) for v,w in pairs]
            for (v,w),r in zip(pairs,compare(groups[a],groups[b],views),strict=True):
                if b=="Upper" and cut=="base":
                    ref = old[v,w]
                    for k in ("low","high","pooled","pair_range"):
                        if r[k] is not None:
                            np.testing.assert_allclose(r[k],float(ref[k]),rtol=0.,atol=1.e-6)
                        else:
                            assert not ref[k]
                table.append(dict(first=a,second=b,**r))
    for name,rows in (("comparisons",table),("integrals",details)):
        with out.with_name(name+".csv").open("w",newline="") as f:
            w = csv.DictWriter(f,list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    out.with_name("checks.json").write_text(json.dumps(checks,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Restrict the temperature and CO priors. Compare terminal estimates including the log normalization of each restricted prior.")))


if __name__=="__main__":
    run()
