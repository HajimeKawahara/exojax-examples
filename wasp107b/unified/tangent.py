"""Check the projected line tail with two centered parameter steps."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from orthramp import factorize
from scipy.stats import chi2

from budget import Source
from carbon import Sulfur
from conserve import Budget
from low_ch4 import model, with_carbon
from model import START, SCALE
from omnibus import (clean, conditional, filters, joint_check, measures,
                     profile, selected, setup, tests)
from solve import STEP, U, best
import retrieval


def run(*chemical):
    out = Path(os.environ["MCEG_RESULT"])
    match,op = conditional()
    lines = clean(match,op)[1][:11]
    temperature = {"labels520":520,"labels545":545}.get(chemical[0] if chemical else "",510)
    engine = Sulfur(jobs=("uMidInterior","uShortInterior","uLongInterior"),
                    grid="uCarbonInterior") if temperature==520 else Sulfur()
    tables = engine.load(temperature)
    cases = (("Three","uWeakRetry",""),("Three","uOtherStart",""),
             ("Three","uPrune","frontCS@"),("Three","uWeakInventory","free-frontCS@"),
             ("EqualHalf","uWeakRetry",""),("EqualHalf","uSulfurAlt","free-frontCS@"))
    results,store = {},{}
    retrieval.SCALE = STEP
    named = bool(chemical and chemical[0] in ("labels","labels520","labels545"))
    if named:
        cases = [case.split("/") for case in chemical[1:]]
        chemical = ()
    if chemical:
        from quench import Cooling, UNITS
        cases = [case.split("/") for case in chemical]
        retrieval.SCALE = np.r_[UNITS,.3]
    for law,job,prefix in cases:
        obs = selected(law+"-full")
        pair = tests(match,law,"")
        c = filters(obs,match,lines,pair)
        tags = [prefix+"30",prefix+"0"] if prefix else ["ppb30","off"]
        if named:
            tags = prefix.split(",")
        if chemical:
            tags = prefix.split(",")
            info = json.loads((U/job/"sources.json").read_text())
        for tag in tags:
            label = "noise"+law+"-full"+tag
            layers,active = None,engine
            if chemical:
                state = info[label+"_510"]
                assert state["precursor"]=="CH4"
                source = Cooling("CH4",510.,state.get("sulfur",1.))
                cut = tag.partition("@")[2].partition("p")[2]
                source.cs_boundary = float(cut)*1.e-6 if cut else None
            stock = tag.startswith(("free-frontCS","free-deepCS"))
            if stock:
                key = label+"_"+str(temperature)
                precursor = json.loads((U/job/"sources.json").read_text())[key]["precursor"]
                source = Source(precursor)
                source.cs_profile = tag.partition("@")[0].partition("~")[2]
            if chemical or stock:
                hyp = Budget(star=3400,inventory=source,profile="front",
                             constraint="limited",trace="CS2")
            else:
                active,plain = with_carbon(engine,tag if named else ("ppb30" if tag.endswith("30") else "off"))
                hyp,layers = model(active,plain)
            fn = hyp.forward(active,tables,temperature,layers)
            sol = best(job,label)
            assert sol.p[1]==temperature and len(sol.p)==len(retrieval.SCALE)
            if chemical:
                np.testing.assert_allclose(510.+sol.p[27]*(sol.p[25]-510.),state["second"])
            np.testing.assert_allclose(fn(sol.p),sol.y,atol=1.e-5,rtol=0.)
            def residual(p):
                return np.r_[obs.residual(fn(p)),(p[10:12]-START[10:12])/SCALE[10:12],0.]
            d,f,_ = profile(job,label,obs)
            key = label+"_"+str(temperature)
            def score(jac,mask):
                f[key+"_jac"],f[key+"_free"] = jac[:,mask],sol.free[mask]
                _,z,u,parts,_ = joint_check.basis(d,f,label)
                fit = factorize(u,noise_std=np.ones(len(z)))
                e = np.asarray(fit.apply(z))
                np.testing.assert_allclose(e,z-u@(u.T@z),atol=1.e-8)
                v = measures(e[None,:],parts,c,pair,setup(u,c,parts))[0]
                return dict(rank=u.shape[1],shift=np.linalg.norm(z-e),
                            q=v[-4],tail=chi2.sf(v[-4],8),peak=v[-3],both=v[-2],sum=v[-1])
            all_cols = np.ones(len(sol.free),bool)
            row = {"saved":score(sol.jac,all_cols)}
            for h in (5.e-5,1.e-5):
                jac = retrieval.jacobian(residual,sol.p,sol.free,delta=h)
                row[str(h)] = score(jac,all_cols)
                if h==5.e-5:
                    if not chemical:
                        row["omit_weak"] = score(jac,~np.isin(sol.free,[8,9]))
                    store[job+"/"+key] = jac
            results[job+"/"+label] = row
            print(job,tag,[round(x["tail"],6) for x in row.values()],flush=True)
    np.savez(out.with_name("jac.npz"),**store)
    out.with_name("tails.json").write_text(json.dumps(results))
    out.write_text(json.dumps(dict(summary="Projected eight-line checks at the same fitted states, changing only the numerical derivatives and inclusion of the weak-gas directions.")))


if __name__=="__main__":
    run(*sys.argv[1:])
