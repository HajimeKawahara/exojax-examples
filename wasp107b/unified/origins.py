"""Propagate the original shifted and adjacent bins through the common planet fit."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from averaging import choices, columns
from band_forecast import visit, estimate, summarize
from marginal import LABELS
from observations import total, means, Observation
from passbands import U, arrays, layout
from phase import observations
from width import experiment


def measurements(g,c,mode):
    if mode=="covariance":
        for law in ("correlated","base","formal","broad","ld"):
            q = total(g,law)
            key = "" if law=="correlated" else law+"_"
            yield key+"native",Observation(np.zeros(len(q)),q,g["wave"],mask=g["use"])
            yield key+"published_edges",means(g,q)
        return
    assert mode=="origins"
    yield from observations(g,c)
    for n in (2,3):
        for i in range(n):
            yield f"width{n}_{i}",experiment(g,c,n,i)


def run(source,mode="origins"):
    out = Path(os.environ["MCEG_RESULT"])
    g,data,_,_ = arrays()
    c = total(g,"correlated")
    ix = layout()[0]["G395H"]
    s = json.loads((U/source/"reference.json").read_text())
    assert s["labels"]==LABELS
    info = dict(np.load(U/source/"draws.npz"))
    pi = info["pi"][info["take"]]
    mass = info["lw"]+s["log_z"]
    y = info["y"]
    raw = columns(y,False,False)
    shifts = dict(Edge=0.,Transfer=mass[:,3]-mass[:,0],Quoted=mass[:,6]-mass[:,0])
    for name,diff,_ in choices(raw[:,:,:,0]-raw[:,:,:,1]):
        if name in ("Mix","equal"):
            shifts[name] = diff
    change = np.column_stack([np.broadcast_to(x,len(pi)) for x in shifts.values()])
    records,weights = {},{}
    anchors = {}
    for name,v in measurements(g,c,mode):
        if v.project is not None:
            np.testing.assert_array_equal(np.asarray(v.project.sum(axis=0)).ravel()>0,g["use"])
            np.testing.assert_allclose(v.project@np.ones(len(data)),1.)
        v.data = v.observe(data)
        ll = visit(y,ix,v)[0]
        if name=="native":
            base = ll
        column = mass[:,0:1]+change+(ll-base)[:,None]
        if name in ("native","published_edges"):
            j = int(name=="published_edges")
            target = mass[:,j:9:3]
            discrepancy = np.max(abs(column[:,:3]-target))
            assert discrepancy<1.e-6,discrepancy
            print(name,"max error",discrepancy,flush=True)
        q = summarize(column)
        _,cov = estimate(column+np.log(pi[:,None]),pi)
        row = dict(channels=len(v.data))
        for i,rule in enumerate(shifts):
            w = np.exp(q.log_weights[:,i])
            row[rule] = dict(log_z=q.log_z[i],ess=q.ess[i],peak=q.peak[i],
                             sd=np.sqrt(cov[i,i]),above=w@(info["p"][:,6]>=-6.),
                             mean_T=w@info["p"][:,1])
        if mode=="covariance":
            offset = q.log_z-v.logdet/2.
            view = "native" if name.endswith("native") else "published_edges"
            if name==view:
                anchors[name] = offset
            if view=="native":
                full = q.log_weights
            for i,rule in enumerate(shifts):
                row[rule]["score_change"] = (offset-anchors[view])[i]
                row[rule]["divergence"] = np.exp(full[:,i])@(full[:,i]-q.log_weights[:,i])
        weights["add_"+name] = q.log_weights[:,0]
        records[name] = row
        print(name,np.round(q.ess,1),flush=True)
    if mode=="covariance":
        assert len(records)==10 and "broad_native" in records
    else:
        assert len(records)==17 and "shift5" in records
    np.savez(out.with_name("weights.npz"),source=source,take=info["take"],**weights)
    out.with_name("origins.json").write_text(json.dumps(records))
    out.write_text(json.dumps(dict(summary="Matched G395H "+mode+" checks at fixed external laws. Compare gas models only at identical sampling and covariance.")))


if __name__=="__main__":
    run(*sys.argv[1:])
