"""Grouped fits. Temperature profiles share one set of opacity matrices."""
from functools import lru_cache
import sys
import numpy as np

from passbands import Sample
from planet import Planet
from solve import Hypothesis, Results, fit_case, start, best


@lru_cache
def observation(view):
    options = dict(native={},means=dict(mode="means"),sing=dict(mode="sing"),
                   poly=dict(level="poly"),linear=dict(level="linear"),
                   pMeans=dict(level="poly",mode="means"),pSing=dict(level="poly",mode="sing"),
                   all=dict(mode="all"),full=dict(cut="full",mode="all"),
                   pFull=dict(level="poly",cut="full",mode="all"),inner=dict(cut="inner",level="poly"),
                   core=dict(cut="core"),noHe=dict(cut="noHe"),noLevel=dict(level="none"),
                   broad=dict(law="correlated"),pBroad=dict(level="poly",law="correlated"))
    return Sample(**options[view])


def options(section):
    if section=="baseline":
        for view in ("native","poly","linear","full","pFull","inner","noLevel"):
            yield view,view,Hypothesis()
    elif section=="sampling":
        for view in ("means","sing","pMeans","pSing","all","core","noHe","broad","pBroad"):
            yield view,view,Hypothesis()
    elif section=="stars":
        for temp in (3000,3400,3800,4000,4200,4800):
            for view in ("native","poly"):
                yield view+str(temp),view,Hypothesis(star=temp)
    elif section=="grains":
        for name in ("MgSiO3","Mg2SiO4","Fe","Al2O3"):
            for i,r in enumerate(np.logspace(-1.5,0.,4)):
                yield name+"r"+str(i),"native",Hypothesis(grain=name,radius=r)
    else:
        raise ValueError(section)


def run(section,grid="grid",ref="",multi="0"):
    engine = Planet()
    report = Results()
    temps = engine.temps if grid=="grid" else list(map(float,grid.split(",")))
    cases = list(options(section))
    for t in temps:
        tables = engine.load(t)
        for tag,view,hyp in cases:
            label = f"{tag}_{t:g}"
            obs = observation(view)
            seeds = [start(t)]
            if ref:
                key = view if view in ("native","poly") else "poly" if view.startswith("p") else "native"
                base = best(ref,key).p.copy()
                base[3:10] = np.maximum(base[3:10],-8.)
                if hyp.grain:
                    base[20] = -7.
                seeds.insert(0,base)
            if multi=="1" and not ref:
                other = start(630 if t<=530 else 450)
                seeds.append(other)
            if multi=="0":
                seeds = seeds[:1]
            sol,spread = fit_case(label,engine,tables,t,obs,hyp,seeds)
            report.add(label,obs,sol,spread)
        del tables
    report.save("Shared planetary fit with standard ExoJAX. Compare per-visit residuals, calibration and physical alternatives.")


if __name__=="__main__":
    run(*sys.argv[1:])
