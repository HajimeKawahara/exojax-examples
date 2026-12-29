"""Repeat selection of the five earlier windows in each projected Gaussian draw."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import block_diag

from criteria import rate
from diagnose import blocks, profile
from family import observation
import joint_check
from passbands import U, VISITS
from trial import digest

assert digest(U/"depot/methods/ordered_windows/windows.py")=="8cecd6bab0b5f56d3b02a5ab733b88a367fbfcf5a3838e80a3da6e58b4a54de9"
sys.path.insert(0,str(U/"depot"))
from methods.ordered_windows.windows import Windows


def test(job,audit,view,tag="CS2+loss285+limited"):
    key = view+tag
    old = json.loads((U/audit/"checks.json").read_text())[key]
    obs = observation(view)
    d,table,_ = profile(job,key,obs)
    label,z,u,_,_ = joint_check.basis(d,table,key)
    assert old["label"]==label
    rows = np.concatenate([obs.rows[k] for k in VISITS[1:]])
    off = rows[0]
    np.testing.assert_array_equal(rows,np.arange(off,len(obs.data)))
    op = block_diag(*(obs.obs[k].white(np.eye(len(obs.rows[k]))) for k in VISITS[1:]))
    score = op.T@(z-u@(u.T@z))[rows]
    c = op.T@(op-u[rows]@(u[rows].T@op))
    sd = np.sqrt(np.diag(c))
    c = (c+c.T)/(2.*np.outer(sd,sd))
    score /= sd
    val,vectors = np.linalg.eigh(c)
    root = vectors*np.sqrt(np.maximum(0.,val))
    fixed,slots,keys = [],[],[]
    for name,ix in blocks(obs):
        if "@" not in name:
            continue
        visit = name.split("@")[0]
        r = obs.rows[visit]-off
        g = ix-off
        np.testing.assert_array_equal(g,np.arange(g[0],g[-1]+1))
        fixed.append((g[0],g[-1]+1,len(g)))
        slots.append((r[0],r[-1]+1,len(g)))
        keys.append(name)
        np.testing.assert_allclose(score[g]@np.linalg.solve(c[np.ix_(g,g)],score[g]),
                                   old["delete"][name]["q"],atol=1.e-6,rtol=0.)
    assert [s[-1] for s in slots]==[8,4,8,3,1]
    rev = slots[:3]+slots[3:][::-1]
    choice = [fixed,slots,rev]
    scans = [Windows(c,s) for s in choice]
    results = [fn(score[None,:]) for fn in scans]
    index = np.argmax([r[0][0] for r in results[1:]])+1
    baseline,peak = results[0][0][0],results[index][0][0]
    assert peak>=baseline-1.e-8
    where = []
    for j,(_,_,width) in zip(results[index][1][0],choice[index]):
        g = np.arange(j,j+width)
        where.append(dict(um=obs.wave[g[[0,-1]]+off].tolist(),n=width,
                   q=score[g]@np.linalg.solve(c[np.ix_(g,g)],score[g])))
    np.testing.assert_allclose(sum(x["q"] for x in where),peak,atol=1.e-7)
    rng = np.random.default_rng(41139)
    def together(x,parts):
        def joint(starts,widths):
            ix = np.hstack([j[:,None]+np.arange(w)
                            for j,(_,_,w) in zip(starts.T,widths,strict=True)])
            z = np.take_along_axis(x,ix,axis=1)
            e = c[ix[:,:,None],ix[:,None,:]]
            return np.sum(z*np.linalg.solve(e,z[:,:,None])[:,:,0],axis=1)
        at,a,b = [joint(r[1],s) for r,s in zip(parts,choice,strict=True)]
        return np.stack([at,np.where(parts[1][0]>=parts[2][0],a,b)])

    q0,q1 = together(score[None,:],results)[:,0]
    np.testing.assert_allclose(q0,old["delete"]["previous"]["q"],atol=1.e-6,rtol=0.)
    draws,unions = [],[]
    for _ in range(60):
        x = rng.standard_normal((500,len(score)))@root.T
        selected = [fn(x) for fn in scans]
        draws.append(np.stack([v[0] for v in selected]))
        unions.append(together(x,selected))
    fixed,a,b = np.hstack(draws)
    at,chosen = np.hstack(unions)
    best = np.maximum(a,b)
    print(view,round(baseline,2),round(peak,2),np.mean(best>=baseline),np.mean(best>=peak),flush=True)
    return dict(label=label,fixed=baseline,maximum=peak,windows=where,
        joint=dict(fixed=q0,chosen=q1,fixed_tail=rate(at>=q0),location=rate(chosen>=q0),
                   same=rate(chosen>=q1),critical95=np.quantile(chosen,.95)),
        original=keys,tail_fixed=rate(fixed>=baseline),tail_location=rate(best>=baseline),
        tail_max=rate(best>=peak),critical95=np.quantile(best,.95))


def run(*items):
    out = Path(os.environ["MCEG_RESULT"])
    rows = {s:test(*s.split("/")) for s in items}
    out.with_name("windows.json").write_text(json.dumps(rows))
    out.write_text(json.dumps(dict(summary="Selected-window sums after repeating the disjoint location search. Conditional on the widths and linearized model.")))


if __name__=="__main__":
    run(*sys.argv[1:])
