"""Separate common line temperature from structure and continua."""
import json
import os
from pathlib import Path

import jax
import numpy as np

from excitation import engine,orthramp_gaussian
from forecast import ROOT,read
from model import LOW,HIGH,START,SCALE
from observations import Conditional,Observation,inputs,means,total
from retrieval import BASE,fit,output_metrics


class Added:
    def __init__(self,g,c,y):
        self.cond = Conditional(g,c,g["use"])
        self.samples = y[g["use"]]
        self.rank = len(self.cond.whitener)
        self.data = self.cond.white(self.samples)
        assert self.rank==g["use"].sum()-len(g["u"])
    def residual(self,y):
        return self.cond.white(self.samples-self.cond.mean(y))
    def whiten(self,j):
        return self.cond.white(self.cond.project(j))


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    c = total(g,"correlated")
    y = np.load(ROOT/"score/released.npy")
    cases = dict(means=means(g,c),columns=Observation(y,c,g["wave"],mask=g["use"]),added=Added(g,c,y))
    ref = read("isoMeans/fits.npz")
    base = read("isoNative/fits.npz")["uniform_p"]
    d = read("lineTemperature/results.npz")
    lines = d["means_gas"].sum(1)
    j = ref["uniform_native_jac"]
    check = np.column_stack([ref["uniform_y"]-y,j])
    v = [x.white(x.observe(check)) for x in (cases["columns"],cases["means"])]
    m = cases["added"].whiten(check)
    np.testing.assert_allclose(v[0].T@v[0],v[1].T@v[1]+m.T@m,rtol=1.e-8,atol=1.e-7)
    t = np.column_stack([j[:,1]-lines,lines])
    np.testing.assert_allclose(t[:,0],d["means_structure"])
    low,high = LOW.copy(),HIGH.copy()
    # Index 12 is unused in an isothermal atmosphere. Its optimizer scale
    # of 0.03 now denotes 150 K in the common opacity temperature.
    low[12],high[12] = -.06,.08
    calc = engine()
    def predict(p):
        return np.asarray(calc(p,ref["uniform_f"],np.full(7,600.+5000.*p[12]-p[1])))
    results,solutions,records = {},{},{}
    for name,obs in cases.items():
        r = obs.residual(ref["uniform_y"])
        white = obs.whiten if name=="added" else lambda a:obs.white(obs.observe(a))
        h = white(j*SCALE[:12])
        x = np.delete(h[:,:10],1,axis=1)
        v = white(t)
        row = records[name] = {}
        for k,key in enumerate(("structure","line")):
            test = orthramp_gaussian(r,np.column_stack([x,150.*v[:,1-k]]),v[:,k:k+1],np.ones(len(r)),
                      gaussian_modes=h[:,10:12],mode_mean=(START[10:12]-ref["uniform_p"][10:12])/SCALE[10:12])
            row[key] = dict(sd=float(test["q"][0]**-.5),shift=float(test["amplitude"][0]))
        print(name,row,flush=True)
        def estimate(label,p,free):
            key = name+"_"+label
            sol = fit(obs,predict,p,free,name=key,bounds=(low,high))
            if sol.status==0:
                sol = fit(obs,predict,sol.p,free,name=key+"_retry",bounds=(low,high))
            if key not in results or sol.cost<results[key].cost:
                results[key] = sol
                sol.pack(solutions,key)
                row[label] = dict(cost=sol.cost,structure=sol.p[1],lines=600.+5000.*sol.p[12],
                                  status=int(sol.status),p=sol.p.tolist())
            return results[key].p
        both = (*BASE,12)
        for start in (base,ref["uniform_p"]):
            p = start.copy()
            p[12] = (p[1]-600.)/5000.
            best = estimate("free",p,both)
        estimate("slope",best,(*both,14))
        for key,i,temps in (("line",12,[350,400,450,500,550,600,650,700,800]),
                            ("structure",1,[400,500,600,700,800,900,1000])):
            for temp in temps:
                p = best.copy()
                p[i] = temp if i==1 else (temp-600.)/5000.
                estimate(key+str(temp),p,[k for k in both if k!=i])
        out.with_name("profile.json").write_text(json.dumps(records,indent=2))
        np.savez(out.with_name("fits.npz"),**solutions)
    out.write_text(json.dumps(dict(summary="Separate temperature diagnostics with free gas abundances and reference radius. Additional modes hold all bin means fixed.",
                                   metrics=output_metrics(results))))


if __name__=="__main__":
    run()
