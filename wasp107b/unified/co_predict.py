"""Joint and conditional odds for the two CO distributions at 30 microbar."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from band_forecast import estimate, selected, summarize, visit, VISITS
from marginal import DEPTH, G_VIEWS
from odds_table import compare, read, supported, U


def likelihoods(y,n,only_external=False):
    full = selected("Three-full")
    def loglike(s,k):
        return visit(y,s.ix[k],s.obs[k],order=n)[0]
    baseline = sum(loglike(full,k) for k in VISITS[1:])
    if only_external:
        return baseline[:,None]
    views = [loglike(selected("Three-"+m),"G395H") for m in G_VIEWS]
    return np.column_stack([baseline+v for v in views]+[baseline])


def columns(src,control=False):
    r = read(src,"reference")
    assert read(r["source"],"stats")["done"]
    small = control and src.startswith("uVisits")
    with np.load(U/src/"draws.npz") as a:
        pi = a["pi"][a["take"]]
        j = r["labels"].index("Edge-omitG395H" if small else "Edge-full") if control else 0
        offset = a["lw"][:,j]+r["log_z"][j]-a["ll"][:,j]+np.log(pi)
        y,ll,p = a["y"],a["ll"],a["p"]
    if not control:
        assert r["labels"]==DEPTH and r["model"] in ("upper","deep")
        np.testing.assert_allclose(p[:,6],np.log10(3.e-8))
    record = dict(model=r["model"],n=len(p),checks={})
    for n in (96,192,384):
        x = likelihoods(y,n,small)
        m,cov = estimate(x+offset[:,None],pi)
        t = summarize(m)
        z = np.column_stack([t.log_z,t.ess,t.peak,np.sqrt(cov.diagonal())])
        if control:
            return z
        valid = [supported(v) for v in z]
        if n==96:
            error = abs(x-ll).max()
            assert error<1.e-6,error
            record["reproduction"] = error
            orig = np.array([r[k] for k in ("log_z","ess","peak","error")]).T
            np.testing.assert_allclose(z,orig,rtol=1.e-7,atol=1.e-6)
        else:
            delta = abs(previous[:,0]-z[:,0]).max()
            record["checks"][n] = [delta,valid==flags]
            if delta<1.e-5 and valid==flags:
                break
        previous,flags = z,valid
    else:
        raise ValueError(record)
    record["values"] = dict(zip(DEPTH,z.tolist(),strict=True))
    w = np.exp(t.log_weights)
    q = [np.quantile(p[:,5],[.16,.5,.84],method="inverted_cdf",weights=a) for a in w.T]
    record["log_CO"] = np.array(q).tolist()
    record["edges"] = (w.T@np.column_stack([p[:,1]==410,p[:,1]==630,p[:,5]>-1,p[:,5]<-11.8])).tolist()
    print(src,len(y),record["checks"],valid,flush=True)
    return record


def baseline():
    pairs = []
    for letter in "AB":
        g = columns("uCH4"+letter+"Ref",True)
        s = columns("uVisitsDrop"+letter+"Ref",True)
        vals = np.vstack([g[:4],s])
        print(letter,np.round(vals,4),flush=True)
        pairs.append(vals)
    shift = np.round(np.mean(pairs,axis=0)[:,0],1)
    return dict(controls=np.array(pairs).tolist(),base=shift.tolist())


def report(dest,*groups):
    runs = {"deep":{},"upper":{}}
    for g in groups:
        rows = read(g,"integrals")
        assert g not in runs[rows["model"]]
        runs[rows["model"]][g] = rows["values"]
    assert all(len(x)==2 for x in runs.values())
    full,cols,bins,sing,drop = DEPTH
    views = ([(v,"")for v in DEPTH]+[(v,drop)for v in DEPTH[:-1]]
             +[(cols,bins),(full,cols),(sing,cols),(sing,bins)])
    table = list(compare(*runs.values(),views))
    for row in table:
        key,base = row["view"],row["relative_to"]
        for m,side in zip(runs,("full","omission")):
            sample = [runs[m][k]for k in row[side].split()]
            changes = [r[key][0]-(r[base][0] if base else 0.) for r in sample]
            if (key,base)==(cols,bins):
                via = [(r[key][0]-r[drop][0])-(r[base][0]-r[drop][0])for r in sample]
                np.testing.assert_allclose(changes,via,atol=1.e-8,rtol=0.)
            row[m] = " ".join(map(str,changes))
    with dest.with_name("comparison.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    job = sys.argv[1]
    if job=="compare":
        report(out,*sys.argv[2:])
        label = "CO at depth versus upper enrichment. Check signs and numerical support before interpreting changes."
    else:
        data = baseline() if job=="guide" else columns(job)
        out.with_name("integrals.json").write_text(json.dumps(data,allow_nan=False))
        label = "Proposal offsets only." if job=="guide" else "CO gradient integral and stellar quadrature checks. Terminal draws only."
    out.write_text(json.dumps(dict(summary=label)))
