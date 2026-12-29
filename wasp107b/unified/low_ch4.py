"""Test lower methane abundances and depletion above a prescribed pressure."""
from dataclasses import replace
from itertools import product
import sys

import jax.numpy as jnp
import numpy as np

from carbon import Sulfur
from family import hypothesis, observation
from refits import PUBLISHED
from retrieval import factors
from solve import Results, best, fit_case


def carbon_inputs(label):
    from linked_carbon import weights
    base,s,amount = label.partition("@")
    tag,key = base.split("+")
    ratio = {"both2":"both@2","CO16":"CO@16"}[key]
    return tag+s+amount,weights(ratio)


def with_carbon(engine,label):
    if "+" not in label:
        return engine,label
    from copy import copy
    from functools import partial
    tag,carbon = carbon_inputs(label)
    scaled = copy(engine)
    scaled.model = partial(engine.model,carbon=carbon)
    return scaled,tag


def model(engine,label,trace=True):
    if "~" in label and "~CS2-" not in label:
        key,limit = label.split("~")
        family,profile = model(engine,key,trace)
        return replace(family,co_cap={"prior":-.8,"pct":-2.}[limit]),profile
    if label.startswith("CS2-") or "~CS2-" in label:
        from strata import Layered
        name,_,amount = label.partition("@")
        assert trace and amount in ("","0","30")
        return Layered(star=3400,trace="CS2",constraint="limited",label=name,
                       methane=np.log10(3.e-8) if amount=="30" else 0.,
                       remove="CH4" if amount=="0" else ""),None
    if label.startswith("CO-"):
        from strata import pattern
        tag,amount = label.split("@")
        assert amount in ("free","ppb30","off")
        family,_ = model(engine,amount,trace)
        return family,jnp.asarray(pattern(engine.pressure,tag)[:7])
    tag = ("CS2" if trace else "plain")+"+loss285+limited"
    family,profile = hypothesis(engine,tag,3400)
    if label=="free":
        return family,profile
    if label=="off":
        return replace(family,remove="CH4"),profile
    if label.startswith("ppb"):
        return replace(family,methane=np.log10(float(label[3:]))-9.),profile
    if label in PUBLISHED:
        return replace(family,methane=PUBLISHED[label][4]),profile
    gas,kind,pressure = label.split("-")
    methane = PUBLISHED[gas][4]
    curve = factors(engine.pressure,"CH4",kind,float(pressure)*1.e-6)
    return replace(family,methane=methane),profile*jnp.array(curve)


def dense_curve(engine,tag,p):
    if "+" in tag:
        plain,carbon = carbon_inputs(tag)
        return dict(profile=dense_curve(engine,plain,p),carbon=carbon)
    case,curve = model(engine,tag)
    if case.methane:
        assert case.methane==p[6]
    if case.remove=="CH4":
        assert p[6]<-20.
    if tag.startswith("CS2-") or "~CS2-" in tag:
        from strata import pattern
        return pattern(engine.pressure,case.label)
    return curve


def run(laws,labels,temperatures,multi="0",trace="CS2",grid="Grid"):
    engine = Sulfur() if grid=="Grid" else Sulfur(
        jobs=tuple("u"+b+grid for b in ("Mid","Short","Long")),grid="uCarbon"+grid)
    out = Results()
    for t in map(int,temperatures.split(",")):
        tables = engine.load(t)
        for law,label in product(laws.split(","),labels.split(",")):
            view = "noise"+law
            obs = observation(view)
            active,case = with_carbon(engine,label)
            family,profile = model(active,case,trace=="CS2")
            job = "uWide" if law.startswith(("Transfer","Short")) else "uCrossLaw"
            original = "noise"+("Transfer" if job=="uWide" else "Mix")+"-fullCS2+loss285+limited"
            init = best(job,original).p
            other = init.copy()
            other[3:10] = [-2.,-3.5,-2.5,-5.8,-4.,-5.,-5.]
            other[15:20],other[22] = .01,-5.
            name = f"{view}{label}_{t}"
            if multi=="restart":
                from odds_table import read
                ref = "uDualInterior" if "~" in label else "uInteriorPrescribed"
                previous = read("uRatioInterior" if "+" in label else ref,"scores")
                base = view+label.split("@")[0]+"@30_"
                if law=="MIRIFlat-full":
                    previous = read("uMiriCO" if "~" in label else "uMiriInside","scores")
                    if "~" in label:
                        base = view+label+"_"
                seeds = [np.array(previous[k]["p"]) for k in (name,base+"510",base+"550")]
            else:
                seeds = {"0":[init],"1":[init,other],"other":[other]}[multi]
            sol,spread = fit_case(name,active,tables,t,obs,family,seeds,profile)
            out.add(name,obs,sol,spread)
        del tables
    out.save("Low methane and prescribed methane depletion. Test the full residuals and line diagnostics before comparing powers.")


if __name__=="__main__":
    run(*sys.argv[1:])
