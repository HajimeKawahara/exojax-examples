"""Minimum number of visits in a finite program, with shared noise sensitivity."""
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from scipy.stats import norm

from repeat import family, project, LEVEL, TARGET
from passbands import U, VISITS
from trial import digest

assert digest(U/"depot/methods/repeat_design/allocation.py")=="d127bf856b9c3764d4bdb28f701954c3076488b9beec3213e82d15cdec08ec0f"
from methods.repeat_design.allocation import choose


def run(first,second,limit="25",dcost="6",laws="reported,Edge,Transfer"):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    a,b = [family(x,float(dcost)) for x in (first,second)]
    n,k = int(limit),len(VISITS)
    menu = np.diff(np.array(list(combinations(range(n+k),k))),axis=1,prepend=-1)-1
    cost = menu.sum(1)
    assert np.all(cost<=n) and menu.min()==0 and np.all(menu.max(0)==n)
    bank = np.column_stack([*a.values(),*b.values()])
    report = dict(A=list(a),B=list(b),required=TARGET,level=LEVEL,visits=VISITS,limit=n,
                  programs=len(cost),tests={})
    weights = {}
    for law in laws.split(","):
        modes = ("native","means","all") if law.endswith("-full") else ("native","means")
        for mode in modes:
            labels = [mode,*VISITS[1:]]
            parts = [project(bank,len(a),tag,law,[3400]) for tag in labels]
            blocks = [np.split(x[0],[len(a)],axis=1) for x in parts]
            for rho in (0.,.05,.20):
                key = f"{mode}_{law}_{rho:g}"
                effective = menu/(1.+rho*(menu-1.))
                r = choose(blocks,effective,cost,TARGET,tol=1.e-6)
                row = dict(status=r.status,calls=r.evaluations,
                    lower=float(r.lower_cost) if np.isfinite(r.lower_cost) else None)
                if r.index is not None:
                    plan,scales = menu[r.index],np.sqrt(effective[r.index])
                    # Raw detector weights apply to each instrument mean.
                    score,variance = np.zeros(len(a)+len(b)),0.
                    for tag,count,s,w,(_,v,x,op,raw) in zip(labels,plan,scales,r.weights,parts,strict=True):
                        h = s*np.asarray(op.adjoint(w))
                        np.testing.assert_allclose(h@x,0.,atol=1.e-6)
                        if count:
                            variance += (rho+(1.-rho)/count)*(h@v.cov@h)
                        score += h@raw
                        weights[key+"_"+tag] = h
                    np.testing.assert_allclose(variance,1.,atol=1.e-7)
                    cut = score[len(a):].max()+norm.isf(LEVEL)
                    gap = score[:len(a)].min()-score[len(a):].max()
                    np.testing.assert_allclose(gap,r.gap,atol=1.e-7)
                    row.update(cost=int(cost[r.index]),plan=plan.tolist(),gap=gap,threshold=cut,
                               power=norm.cdf(score[:len(a)].min()-cut))
                report["tests"][key] = row
                print(key,row["status"],row.get("plan"),row.get("gap"),flush=True)
            dest.with_name("choices.json").write_text(json.dumps(report))
    np.savez(dest.with_name("weights.npz"),**weights)
    dest.write_text(json.dumps(dict(summary="Minimum repeat counts for single contrasts on finite families. Conditional on template stability and the stated covariance.")))


if __name__=="__main__":
    run(*sys.argv[1:])
