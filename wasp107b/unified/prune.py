"""Reduced fits with H2S absent and optional fixed CH4 and NH3 tests."""
from dataclasses import dataclass, replace
from itertools import product
import sys

import numpy as np

from carbon import Sulfur
from family import Family, hypothesis, observation
from solve import Results, best, fit_case


@dataclass(frozen=True)
class Sparse(Family):
    ammonia: float = -30.

    def parameters(self,p,obs):
        p,free,lo,hi = super().parameters(p,obs)
        p[8:10] = self.ammonia,-30.
        return p,free[(free!=8)&(free!=9)],lo,hi


def model(engine,label):
    name,amount,*nh3 = label.split("@")
    assert nh3 in ([],["1245"],["10000"])
    head,*options = name.split("+")
    assert head in ("front","frontCS","uniform","uniformCS")
    key = ("CS2" if head.endswith("CS") else "plain")+"+limited"
    if head.startswith("front"):
        key += "+loss285"
    case,profile = hypothesis(engine,"+".join([key,*options]),3400)
    assert case.remove in ("","H2O","CO","CO2","SO2")
    logx = 0.
    if amount!="fit":
        logx = np.log10(float(amount))-9. if float(amount)>0. else -30.
    return Sparse(**(vars(case)|{"methane":logx}),
                  ammonia=np.log10(int(nh3[0])*1e-9) if nh3 else -30.),profile


def measurement(view):
    rule,_,subset = view[5:].partition("-")
    if subset not in ("infrared","addG395H"):
        return observation(view)
    from errors import Sample, law
    visits = ["F322W2","F444W","MIRI"]
    if rule in ("Tied","Quiet","Bend","Cameras","Coupled","Levels","Smooth","Jump"):
        from errors import continuum
        def covariance(k,w,s):
            if k=="MIRI":
                return law(k,w,s,"Quoted") if rule in ("Bend","Coupled") else np.diag(s*s)
            if rule in ("Cameras","Coupled"):
                return law(k,w,s,"Quoted")
            x = continuum(w,1)
            columns = {"Levels":x[:,:1],"Smooth":x[:,:2],"Jump":x[:,2:]}
            a = columns.get(rule,x[:,:0])
            return np.diag(s*s)+300.**2*(a@a.T)
        sample = Sample(subset=visits,covariance=covariance)
        for k in ("F322W2","F444W"):
            sample.design[k] = sample.design[k][:,:0]
            sample.remove[k] = sample.remove[k][:,:0]
        return sample
    if subset=="addG395H":
        visits.insert(0,"G395H")
    return Sample(subset=visits,level="none",covariance=lambda k,w,s:law(k,w,s,rule))


def run(views,labels,temps,source,multi="0"):
    out = Results()
    engine = Sulfur()
    for t in map(int,temps.split(",")):
        tables = engine.load(t)
        for view,label in product(views.split(","),labels.split(",")):
            tag = view+label+"_"+str(t)
            obs = measurement(view)
            seed = view.split("-")[0]
            if view.endswith(("-infrared","-addG395H")):
                seed = "noiseThree"
            a = best(source,seed+"-fullCS2+loss285+limited+noCH4").p.copy()
            case,profile = model(engine,label)
            if view.startswith("noiseQuiet-"):
                case = replace(case,star=0)
            if not case.methane:
                a[6] = -6.
            b = a.copy()
            b[0] += 500.
            b[3:10],b[22] = [-1.5,-3.,-3.,-7.,-5.,-7.,-5.],-5.
            b[15:20] = .01
            if multi=="cross":
                import json
                from passbands import U
                old = json.loads((U/"uNHCameraTop/scores.json").read_text())
                key = (view+label).removesuffix("@10000")
                seeds = [np.array(old[key+suffix+"_630"]["p"]) for suffix in ("","@10000")]
            else:
                seeds = [a,b] if int(multi) else [a]
            fit,spread = fit_case(tag,engine,tables,t,obs,case,seeds,profile)
            np.testing.assert_array_equal(fit.p[8:10],[case.ammonia,-30.])
            assert fit.p[6]==case.methane if case.methane else 6 in fit.free
            out.add(tag,obs,fit,spread)
        del tables
    out.save("Reduced inventory. H2S absent. NH3 absent or fixed in ppb. CH4 fitted or fixed in ppb. Other abundances profiled on the stated measurements.")


if __name__=="__main__":
    run(*sys.argv[1:])
