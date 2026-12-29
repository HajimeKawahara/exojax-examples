"""Repeat the contrast-only temperature fits from interior starting points."""
import json
import os
from pathlib import Path

import jax
import numpy as np

from thermometry import Added,BASE,LOW,HIGH,engine,fit,inputs,total,read,ROOT,output_metrics


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    g = inputs()
    obs = Added(g,total(g,"correlated"),np.load(ROOT/"score/released.npy"))
    d = read("thermometry/fits.npz")
    low,high = LOW.copy(),HIGH.copy()
    low[12],high[12] = -.06,.08
    calc = engine()
    f = read("isoMeans/fits.npz")["uniform_f"]
    def predict(p):
        return np.asarray(calc(p,f,np.full(7,600.+5000.*p[12]-p[1])))
    results,solutions,rows = {},{},{}
    def estimate(label,i=None,temp=None):
        sols = []
        for tag in ("structure500","free"):
            p = d["added_"+tag+"_p"].copy()
            p[3:10] = np.clip(p[3:10],-8.,-.6)
            p[1] = np.clip(p[1],370.,920.)
            free = [k for k in (*BASE,12) if k!=i]
            if i is not None:
                p[i] = temp if i==1 else (temp-600.)/5000.
            if label=="slope":
                free.append(14)
            name = label+"_"+tag
            sol = fit(obs,predict,p,free,name=name,bounds=(low,high),maxiter=140,tol=1.e-8)
            if sol.status==0:
                sol = fit(obs,predict,sol.p,free,name=name+"_retry",bounds=(low,high),maxiter=140,tol=1.e-8)
            sols.append(sol)
            sol.pack(solutions,name)
        chosen = min(sols,key=lambda r:r.cost)
        chosen.pack(solutions,label)
        results[label] = chosen
        p = chosen.p
        rows[label] = dict(cost=chosen.cost,structure=p[1],lines=600.+5000.*p[12],status=int(chosen.status),
                 opt=chosen.optimality,p=p.tolist(),spread=abs(sols[1].cost-sols[0].cost))
        np.savez(out.with_name("fits.npz"),**solutions)
        out.with_name("profile.json").write_text(json.dumps(rows,indent=2))
    estimate("free")
    estimate("slope")
    for key,i,temps in (("line",12,[310,350,400,450,500,550,600,650,700,800]),
                        ("structure",1,[350,400,500,600,700,800,900,1000])):
        for t in temps:
            estimate(key+str(t),i,t)
    out.write_text(json.dumps(dict(summary="Contrast-only diagnostic with two interior starts. Compare global minima and boundary effects before interpreting line temperatures.",
                        metrics=output_metrics(results))))
