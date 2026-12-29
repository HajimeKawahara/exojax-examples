"""A common change in the 13C/12C ratios or changes in just CO or CO2."""
from copy import copy
from functools import partial
from itertools import product
import json
import os
from pathlib import Path
import sys

from hapi import abundance
import jax.numpy as jnp
import numpy as np
from orthramp import factorize

from carbon import Sulfur
from detail import conditional
from family import hypothesis, observation
from model import SCALE, START
from passbands import U, layout
from solve import best, contamination, fit_case, Results, STEP
from trial import digest
from methods.isotopologue_weights.weights import partition

assert digest(U/"depot/methods/isotopologue_weights/weights.py")=="6c423f51424e64eff7c63fb7573b0784fd583d8ef2e51d85788e8925f639d340"
REF = np.array([[abundance(i,j) for j in (1,2)] for i in (5,2)])
TAG = "CS2+loss285+limited"


def weights(name):
    gas,value = name.split("@")
    assert gas in ("both","CO","CO2")
    ratio = np.where([gas!="CO2",gas!="CO"],float(value),1.)
    a,b = REF.T
    x,w = partition(REF,np.c_[np.ones(2),ratio],[[False,False],[False,True]])
    # Compare with the earlier explicit isotope redistribution in gpu/linked.py.
    scale = ratio*(a+b)/(a+ratio*b)
    np.testing.assert_allclose(x[:,0],a+b*(1.-scale),atol=1.e-14,rtol=0.)
    np.testing.assert_allclose(w[:,1],scale*[b[0],1.],rtol=1.e-13)
    np.testing.assert_allclose(x.sum(1),a+b)
    return jnp.asarray(w)


def screen(*items):
    dest = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    ix = layout()[0]["G395H"][obs.mask]
    engine = Sulfur()
    _,f = hypothesis(engine,TAG,3400)
    rows = {}
    for item in items:
        job,view,label = item.split("/")
        sol = best(job,view+label)
        p = sol.p
        t = int(p[1])
        v = observation(view)
        tables = engine.load(t)
        lines,masses = engine.traces(t,["CS2"])
        trace = lines,jnp.full((1,len(engine.pressure)),10.**p[22]),masses
        z = np.r_[v.residual(sol.y),(p[10:12]-START[10:12])/SCALE[10:12]]
        np.testing.assert_allclose(z@z,sol.cost,atol=1.e-6)
        design = sol.jac[:-1]*STEP[sol.free]
        fit = factorize(design,noise_std=np.ones(len(z)))
        def project(x):
            return np.asarray(fit.adjoint(fit.apply(x)))
        r = project(z)
        g = obs.data-sol.y[ix]
        records = {}
        for gas,ratio in product(("both","CO","CO2"),(1,0,.5,2,4,16)):
            if ratio==1 and gas!="both":
                continue
            name = f"{gas}@{ratio}"
            pred = engine.model(p[:15],f,tables,trace,carbon=weights(name))
            delta = np.asarray(pred)*contamination(p,3400)-sol.y
            if ratio==1:
                assert np.max(abs(delta))<1.e-5
            d = np.r_[v.white(v.observe(delta)),0.,0.]
            a = project(d)
            fixed = d*(d-2*z)
            local = a*(a-2*r)
            parts = {k:float(local[i].sum()) for k,i in v.rows.items()}
            parts["constraints"] = float(local[-2:].sum())
            bins,extra = [(b@delta[ix])@(b@(delta[ix]-2*g)) for b in (op.bin_operator,op.T)]
            check = obs.white(delta[ix])@obs.white(delta[ix]-2*g)
            np.testing.assert_allclose(bins+extra,check,atol=1.e-6)
            records[name] = dict(fixed=fixed.sum(),projected=local.sum(),parts=parts,
                matched_means=bins,detail=extra,norm=np.linalg.norm(a),max_ppm=np.max(abs(delta)))
        del tables,lines,masses,trace
        print(item,records["both@1"]["max_ppm"],flush=True)
        rows[item] = records
    dest.with_name("deltas.json").write_text(json.dumps(rows))
    dest.write_text(json.dumps(dict(summary="Changes at the fitted states and after local projection. Matched G395H decomposition holds parameters fixed. Use nonlinear checks.")))


def fit(views,labels,temperatures,tag=TAG,multi="0",widths=""):
    engine = Sulfur()
    result = Results()
    if tag.startswith("profiles="):
        from strata import Layered
        cases = {k+"|":(Layered(star=3400,trace="CS2",constraint="limited",label=k,
                                 methane=np.log10(3.e-8)),None)
                 for k in tag.split("=")[1].split(",")}
    else:
        cases = {"":hypothesis(engine,tag,3400)}
    for t,width in product(map(int,temperatures.split(",")),widths.split(",")):
        tables = engine.load(t)
        if width:
            from widths import change
            assert t==510 and width in ("Ref","Half","Double")
            tables = change(tables,"uWidths"+width,"CO")
        for v,name,case in product(views.split(","),labels.split(","),cases):
            family,profile = cases[case]
            obs = observation(v)
            modified = copy(engine)
            modified.model = partial(engine.model,carbon=weights(name))
            key = v+case+name+("|"+width if width else "")+"_"+str(t)
            p = best("uCrossLaw","noiseMix-full"+TAG).p
            other = best("uEdgeView","noiseEdge-means"+TAG).p
            sol,spread = fit_case(key,modified,tables,t,obs,family,
                [p,other] if int(multi) else [p],profile)
            result.add(key,obs,sol,spread)
        del tables
    result.save("Common or separate carbon isotope sensitivity at fixed parent abundances per forward evaluation. Other parameters reoptimized for each fit.")


if __name__=="__main__":
    (screen if sys.argv[1]=="screen" else fit)(*sys.argv[2:])
