"""Incremental log odds on windows of the released G395H spectrum."""
import csv
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from band_forecast import archived, estimate, summarize, visit
from detail import conditional, Conditional, layout, U
from odds_table import compare, read


WINDOWS = dict(core=(3.28,3.36),blue=(3.05,3.28),both=(3.05,3.36),
               red=(3.36,3.55),guard=(3.184,3.236),CO=(4.5,5.))
LAWS = ("Edge","Transfer","Mix")


def views(a,check):
    obs,op = conditional()
    ix = layout()[0]["G395H"][obs.mask]
    def score(t,order=96):
        v = SimpleNamespace(white=lambda x:x,data=t@obs.data,project=csr_matrix(t))
        return visit(a["y"],ix,v,order=order)[0]
    base = score(op.bin_operator)
    ll = score(np.vstack((op.bin_operator,op.T)))-base
    error = max(np.max(abs(ll-a["ll"][:,i]+a["ll"][:,i+1])) for i in (0,3,6))
    assert error<1.e-6,error
    results = dict(means=ll*0.,native=ll)
    ranks = {}
    for key,(lo,hi) in WINDOWS.items():
        mask = (obs.wave>=lo)&(obs.wave<=hi)
        if key=="flanks":
            mask &= (obs.wave<4.52)|(obs.wave>4.82)
        for label,m in ((key,mask),("outside_"+key,~mask)):
            sub = Conditional(obs.cov,op.bins,m)
            ranks[label] = [int(m.sum()),int(sub.rank)]
            t = np.vstack((op.bin_operator,sub.T))
            results[label] = score(t)-base
            if check:
                ref = Conditional(obs.cov,op.bins,m,rtol=1.e-10)
                assert sub.rank==ref.rank
                test = score(np.vstack((op.bin_operator,ref.T)),192)-base
                error = max(error,np.max(abs(test-results[label])))
                assert error<1.e-6,error
            print(label,ranks[label],error,flush=True)
    return results,ranks,error


def run(out,src="check",atoms=None):
    check = src=="check"
    a = archived() if check else dict(np.load(U/src/"draws.npz"))
    results,ranks,error = views(a,check)
    info = dict(source=src,ranks=ranks,error=error)
    if not check:
        r = read(src,"reference")
        pi = a["pi"][a["take"]]
        m = a["lw"]+r["log_z"]
        with np.load(U/atoms/"draws.npz") as b:
            np.testing.assert_array_equal(b["take"],a["take"])
            mass = np.column_stack((m[:,1],m[:,4],m[:,1]+b["shift"]))
        data = {}
        for key,diff in results.items():
            w,cov = estimate(mass+diff[:,None]+np.log(pi[:,None]),pi)
            q = summarize(w)
            for k,row in zip(LAWS,np.c_[q.log_z,q.ess,q.peak,np.sqrt(cov.diagonal())]):
                data[k+"-"+key] = row.tolist()
        info.update(model=r["model"],seed=read(r["source"],"stats")["seed"],data=data)
    out.with_name("regions.json").write_text(json.dumps(info))


def table(out,control,*jobs):
    with (U/control/"integrals.csv").open() as f:
        ref = {(r["source"],r["view"]):[float(r[k]) for k in ("log_z","ess","peak","sd")]
               for r in csv.DictReader(f) if r["view"] in
               [k+"-"+v for k in LAWS for v in ("means","native")]}
    groups,seeds = {},set()
    ranks = read(jobs[0],"regions")["ranks"]
    for job in jobs:
        a = read(job,"regions")
        assert a["seed"] not in seeds and ranks==a["ranks"]
        seeds.add(a["seed"])
        for law in LAWS:
            for key in ("means","native"):
                tag = law+"-"+key
                np.testing.assert_allclose(a["data"][tag],ref[a["source"],tag],rtol=0.,atol=1.e-6)
        groups.setdefault(a["model"],{})[a["source"]] = a["data"]
    gas = groups.pop("gas")
    pairs = [("native","means")]
    for k in WINDOWS:
        pairs.extend([(k,"means"),("native","outside_"+k)])
    cases = [(l+"-"+i,l+"-"+j) for l in LAWS for i,j in pairs]
    rows = [dict(model=k,**row) for k,v in groups.items() for row in compare(gas,v,cases)]
    with out.with_name("windows.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    dest = Path(os.environ["MCEG_RESULT"])
    if sys.argv[1]=="blend":
        del sys.argv[1]
        WINDOWS = dict(feature=(4.52,4.82),flanks=WINDOWS["CO"])
    if sys.argv[1]=="table":
        table(dest,*sys.argv[2:])
    else:
        run(dest,*sys.argv[1:])
    dest.write_text(json.dumps(dict(summary="Native G395H windows added first and last, conditional on 528 means. Reused data and overlapping comparisons.")))
