"""Test the methane Q means under predictions conditioned on other wavelengths."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import logsumexp

from band_forecast import archived, estimate, summarize, visit
from detail import conditional, Conditional, layout, U
from odds_table import read, supported
from passbands import spec
from regions import WINDOWS


SETS = ("blue","guard","red","CO","outside_core")


def run(out,src="check",band="",windows=""):
    check = src=="check"
    a = archived() if check else dict(np.load(U/src/"draws.npz"))
    obs,op = conditional()
    ix = layout()[0]["G395H"][obs.mask]
    bins = op.bins
    w = spec("means").wave
    lo,hi = WINDOWS["core"]
    keep = (w<lo)|(w>hi)
    assert keep.sum()==505
    ranks,ll = {},{}
    error = 0.

    def measure(key,t):
        nonlocal error
        v = SimpleNamespace(white=lambda x:x,data=t@obs.data,project=csr_matrix(t))
        ll[key] = visit(a["y"],ix,v)[0]
        if check:
            error = max(error,np.max(abs(ll[key]-visit(a["y"],ix,v,order=192)[0])))
        ranks[key] = len(t)
        print(key,len(t),error,flush=True)

    measure("means",op.bin_operator)
    measure("without",Conditional(obs.cov,bins[keep],np.ones(len(ix),bool)).bin_operator)
    measure("native",np.vstack((op.bin_operator,op.T)))
    for k in SETS:
        lo,hi = WINDOWS[k.removeprefix("outside_")]
        mask = (obs.wave>=lo)&(obs.wave<=hi)
        if k=="outside_core":
            mask = ~mask
        for label,b in ((k,bins),("no_"+k,bins[keep])):
            q = Conditional(obs.cov,b,mask)
            measure(label,np.vstack((q.bin_operator,q.T)))
            if check:
                assert Conditional(obs.cov,b,mask,rtol=1.e-10).rank==q.rank
    result = dict(source=src,ranks=ranks)
    i,j = 1,0
    if not check:
        ref = read(src,"reference")
        old = read(band,"bands")
        assert old["source"]==src
        i,j = [ref["labels"].index("Edge-"+k) for k in ("means","native")]
        pi = a["pi"][a["take"]]
        m = a["lw"][:,i]+ref["log_z"][i]-ll["means"]
        z,cov = estimate((m+np.log(pi))[:,None]+np.stack(list(ll.values()),axis=1),pi)
        e = summarize(z)
        data = dict(zip(ll,np.c_[e.log_z,e.ess,e.peak,np.sqrt(cov.diagonal())].tolist()))
        for k,name in (("means","means"),("without","means-core"),("native","native")):
            np.testing.assert_allclose(data[k],old["data"]["Edge-"+name],rtol=0.,atol=1.e-6)
        if windows:
            control = read(windows,"regions")
            assert control["source"]==src
            for k in SETS:
                np.testing.assert_allclose(data[k],control["data"]["Edge-"+k],rtol=0.,atol=1.e-6)
        data["columns_out"] = old["data"]["Edge-native-core"]
        result.update(model=ref["model"],seed=old["seed"],data=data)
    error = max(error,np.max(abs(ll["native"]-ll["means"]-a["ll"][:,j]+a["ll"][:,i])))
    assert error<1.e-6,error
    result["error"] = error
    out.with_name("branch.json").write_text(json.dumps(result))


def table(out,jobs):
    groups = {"gas":{},"noCH4":{}}
    seeds = set()
    for j in jobs:
        a = read(j,"branch")
        assert a["seed"] not in seeds and a["ranks"]==read(jobs[0],"branch")["ranks"]
        seeds.add(a["seed"])
        groups[a["model"]][a["source"]] = a["data"]
    first = ["means","without"]
    outside = ["outside_core","no_outside_core"]
    end = ["native","columns_out"]
    def changes(x):
        return [x[0]-x[1],x[2]-x[3],x[2]-x[3]-x[0]+x[1]]
    def close(x):
        first,other,interaction = changes(x)
        detail,edge = x[4]-x[2],x[3]-x[5]
        diff = x[4]-x[5]-first
        assert abs(interaction+detail+edge-diff)<1.e-7
        return first,other,interaction,detail,edge,x[4]-x[5],diff
    result = {}
    for k in (*SETS,"closure"):
        labels = first+(outside+end if k=="closure" else [k,"no_"+k])
        f = close if k=="closure" else changes
        kept,columns = [],[]
        for group in groups.values():
            keep = [s for s,data in group.items() if all(supported(data[name]) for name in labels)]
            kept.append(keep)
            columns.append(np.array([[group[s][name][0] for name in labels] for s in keep]))
        item = dict(kept=kept)
        if all(kept):
            x,y = columns
            values = np.stack([f(i-j) for i in x for j in y])
            pooled = f(logsumexp(x,axis=0)-np.log(len(x))-logsumexp(y,axis=0)+np.log(len(y)))
            item.update(pooled=pooled,low=values.min(0).tolist(),high=values.max(0).tolist(),
                        stable=((np.ptp(values,axis=0)<.5)&(min(map(len,kept))>=2)).tolist())
        result[k] = item
    out.with_name("interaction.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    dest = Path(os.environ["MCEG_RESULT"])
    if sys.argv[1]=="table":
        table(dest,sys.argv[2:])
    else:
        run(dest,*sys.argv[1:])
    dest.write_text(json.dumps(dict(summary="Interaction of Q-branch means with the native information at other wavelengths. Reused Edge measurements.")))
