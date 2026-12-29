"""Seek a counterexample near the two optimal methane spectra."""
from copy import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
from carbon import Sulfur
from diagnose import native_runs
from detail import conditional
from errors import selected
from family import hypothesis
from full_pairs import distance, square
import joint_check
from model import SCALE, START
from passbands import U
from solve import best, fit_case, Results

BASE = "CS2+loss285+limited+"
RATIOS = ["fixNEMESIS","fixATMO"]


def keys(law,t,ratio,fraction):
    prefix = "noise"+law+"-full"+BASE
    return [prefix+k+"-"+ratio[3:]+"-"+str(fraction)+"_"+str(t) for k in ("noCH4",ratio)]


def fit(law,source,temps):
    engine = Sulfur()
    view = "noise"+law+"-full"
    obs = selected(law+"-full")
    orig = json.loads((U/source/"scores.json").read_text())
    result = Results()
    for t in map(int,temps.split(",")):
        grid = engine.load(t)
        with np.load(U/source/"fits.npz") as data:
            for ratio in RATIOS:
                for i,k in enumerate(["noCH4",ratio]):
                    tag = BASE+k
                    other = BASE+("noCH4" if i else ratio)
                    row = orig[view+tag+"_"+str(t)]
                    y = data[view+other+"_"+str(t)+"_y"]
                    model,f = hypothesis(engine,tag,3400)
                    for percent in (25,50):
                        name = keys(law,t,ratio,percent)[i]
                        altered = copy(obs)
                        altered.data = obs.data+.01*percent*(obs.observe(y)-obs.data)
                        sol,_ = fit_case(name,engine,grid,t,altered,model,[np.array(row["p"])],f)
                        sol.chi = square(obs.residual(sol.y))
                        np.testing.assert_allclose(sol.penalty,square((sol.p[10:12]-START[10:12])/SCALE[10:12]),atol=1.e-6)
                        result.add(name,obs,sol)
        del grid
    result.save("Ordinary fits to mixtures of the measurement and a competitor as candidate points only. Stored costs always use the original measurements.")


def check(obs,key,y,p):
    # Supply one zero column to the old checker. No parameters are refitted.
    tag = "fixed_"+str(int(p[1]))
    table = {"fixed_best":p,tag+"_p":p,tag+"_y":y,tag+"_jac":np.zeros((len(obs.data)+3,1)),
             tag+"_free":np.array([0])}
    inp = SimpleNamespace(obs=obs.obs,residual=obs.residual)
    inp.remove = {k:v for k,v in obs.remove.items() if k!="G395H"}
    _,z,u,parts,_ = joint_check.basis(inp,table,"fixed")
    assert u.shape[1]==0
    r = joint_check.check(inp,table,"fixed",np.random.default_rng(190014))
    r["label"] = key
    r["native_scan"] = native_runs(z,u,parts,obs.wave)
    block = min(2*b["smaller_tail"]["estimate"] for b in r["blocks"].values())
    region = min(b["tail"]["lo"] for b in r["regions"].values())
    r["ok"] = bool(min(6*block,region,r["native_scan"]["bonferroni"],r["tail"])>.05)
    return r


def score(*jobs):
    dest = Path(os.environ["MCEG_RESULT"])
    joint_check.N = 30000
    _,op = conditional()
    results,checks = {},{}
    for item in jobs:
        job,source,law,temps = item.split("/")
        obs = selected(law+"-full")
        table = json.loads((U/job/"scores.json").read_text())
        with np.load(U/job/"fits.npz") as data:
            for t in map(int,temps.split(",")):
                for ratio in RATIOS:
                    for percent in (25,50):
                        labels = keys(law,t,ratio,percent)
                        ys,ps,dq,ok = [],[],[],[]
                        for k,name in zip(("noCH4",ratio),labels):
                            ref = best(source,"noise"+law+"-full"+BASE+k)
                            row = table[name]
                            y,p = data[name+"_y"],np.array(row["p"])
                            assert p[1]==t and p[6]==ref.p[6]
                            r = check(obs,name,y,p)
                            checks[name] = r
                            np.testing.assert_allclose(r["total"],row["cost"],atol=1.e-6,rtol=0.)
                            ys.append(y)
                            ps.append(p)
                            dq.append(float(row["cost"]-ref.cost))
                            ok.append(r["ok"] and dq[-1]<=3. and row["status"]>0 and row["optimality"]<5.)
                        delta = ys[0]-ys[1]
                        scale = square((ps[0][10:12]-ps[1][10:12])/SCALE[10:12])
                        dist = {k:distance(delta,scale,k,op) for k in ("Mix","Transfer","Red","Edge")}
                        passed = all(ok) and dist[law]["power_with_constraints"]<.80
                        ident = f"{law}/{ratio}/{t}/{percent}"
                        results[ident] = dict(job=job,keys=labels,extra_q=dq,distances=dist,passed=bool(passed))
                        print(ident,np.round(dq,3),round(dist[law]["power_with_constraints"],3),passed,flush=True)
    dest.with_name("checks.json").write_text(json.dumps(checks))
    dest.with_name("pairs.json").write_text(json.dumps(results))
    dest.write_text(json.dumps(dict(summary="Oracle powers for nearby physical states. Passing requires a fixed-state residual check on both actual spectra and small cost changes.")))


if __name__=="__main__":
    (fit if sys.argv[1]=="fit" else score)(*sys.argv[2:])
