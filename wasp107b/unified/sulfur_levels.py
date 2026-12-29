"""Point forecasts of two bands under the existing CS2 and CO profile families."""
from itertools import product
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr
from scipy.stats import combine_pvalues, norm

from band_shape import BANDS, SHIFT, predict, read
from errors import law
from passbands import Sample, U
from solve import Results, best, contamination, fit_case
from strata import Layered, Sulfur


def sample(view,omit,shifted=False,only="",rule="Three"):
    mode = "all" if view=="full" else view
    bands = SHIFT if shifted else BANDS
    if ":" in only:
        from passbands import arrays
        k,start,count = only.split(":")
        i,n = int(start),int(count)
        w = arrays()[-1][k][0].mean(0)
        assert 0<=i<=len(w)-n and n>0 and omit
        removed = {k:[(w[i],w[i+n-1])]}
    else:
        removed = {k:[bands[k]] for k in ([only] if only else bands)} if omit else None
    return Sample(mode=mode,cut="full",level="none",omit=removed,
                  covariance=lambda k,w,s:law(k,w,s,rule))


def fit(profiles,temperatures,views="full",cases="keep,drop",restart="",rule="Three"):
    assert rule in ("Three","MIRIFlat")
    engine = Sulfur() if rule=="Three" else Sulfur(
        jobs=("uMidInterior","uShortInterior","uLongInterior"),grid="uCarbonInterior")
    out = Results()
    anchor = best("uWeakRetry","noiseThree-fullppb30")
    from refits import PUBLISHED
    ch4 = {k:v[4] for k,v in PUBLISHED.items()}
    ch4.update({"":np.log10(3.e-8),"off":-30.})
    ch4["30"] = ch4[""]
    models = {}
    for k in profiles.split(","):
        tag,_,amount = k.partition("@")
        args = dict(label=tag,star=3400,trace="CS2",constraint="limited")
        if amount.startswith("CO"):
            from co_range import Amount
            models[k] = Amount(**args,methane=ch4[""],fixed=np.log10(float(amount[2:]))-6.)
        else:
            models[k] = Layered(**args,methane=ch4[amount])
    data = {}
    for view,state in product(views.split(","),cases.split(",")):
        only = state.removeprefix("peak") if state not in ("keep","drop","peak") else ""
        assert only.split(":")[0] in ("",*BANDS)
        obs = sample(view,state!="keep",state.startswith("peak"),only,rule)
        n = {"full":3020,"native":3007,"means":528,"sing":576}[view]
        count = {"keep":0,"F444W":20,"MIRI":3}.get(only or state,23)
        if ":" in only:
            count = int(only.split(":")[2])
            state = only.replace(":","x")
        assert len(obs.data)==n+345-count
        data[dict(keep="",drop="gap-").get(state,state+"-")+view] = obs
    for t in map(int,temperatures.split(",")):
        tables = engine.load(t)
        if t==anchor.p[1] and "base" in models:
            y = models["base"].forward(engine,tables,t)(anchor.p)
            np.testing.assert_allclose(y,anchor.y,atol=1.e-6,rtol=0.)
        for (view,obs),(name,hyp) in product(data.items(),models.items()):
            p = anchor.p.copy()
            alt = p.copy()
            alt[3:10] = [-2.,-3.5,-2.,-5.8,-4.,-5.,-5.]
            alt[15:20],alt[22] = .01,-4.2
            key = f"noise{rule}-{view}{name}_{t}"
            seeds = [p,alt]
            if restart:
                assert (t,rule) in ((510,"Three"),(520,"MIRIFlat"))
                stem = f"noise{rule}-{view}"+name.split("@")[0]+"@"
                amounts = ["off","ATMO","NEMESIS"]
                if rule=="MIRIFlat" and "~" not in name:
                    amounts.append("30")
                seeds = [best(restart,stem+k).p.copy() for k in amounts]
                if view!="full":
                    seeds.append(best(restart,f"noise{rule}-full"+name).p.copy())
            sol,d = fit_case(key,engine,tables,t,obs,hyp,seeds)
            assert sol.status>0 and sol.optimality<20 and sol.p[6]==hyp.methane
            if hasattr(hyp,"fixed"):
                assert sol.p[5]==hyp.fixed
            out.add(key,obs,sol,d)
        del tables
    out.save("CS2 and CO gradients at fixed methane. The split opacity control has no single physical composition.")


def single(job):
    dest = Path(os.environ["MCEG_RESULT"])
    rows = read(job,"scores")
    results = {}
    with np.load(U/job/"fits.npz") as f:
        for k,shifted in product(BANDS,(False,True)):
            prefix = "noiseThree-"+("peak" if shifted else "")+k+"-"
            planets,labels = [],[]
            for name,r in rows.items():
                if not name.startswith(prefix):
                    continue
                view = next(v for v in ("native","means","sing") if name.startswith(prefix+v))
                train = sample(view,True,shifted,k)
                y = f[name+"_y"]
                np.testing.assert_allclose(list(train.costs(y).values()),list(r["chi"].values()),atol=1.e-6)
                labels.append(name)
                planets.append(y/contamination(np.array(r["p"]),3400))
            estimates = []
            for n in (96,192):
                _,s,w,z = predict(k,None,n,"Three",planets=np.array(planets),shifted=shifted)
                estimates.append(np.column_stack([s,(np.exp(w)*ndtr(z)).sum(1)]))
            np.testing.assert_allclose(*estimates,atol=1.e-5,rtol=0.)
            results.update(zip(labels,estimates[-1].tolist(),strict=True))
    assert results.keys()==rows.keys()
    dest.with_name("bands.json").write_text(json.dumps(results,allow_nan=False))
    dest.write_text(json.dumps(dict(summary="Single withheld band, conditional log density and level CDF for each fixed training fit.")))


def score(*jobs):
    shifted = jobs[0]=="peak"
    if shifted:
        jobs = jobs[1:]
    prefix = "noiseThree-peak-" if shifted else "noiseThree-gap-"
    dest = Path(os.environ["MCEG_RESULT"])
    planets,labels = [],[]
    for job in jobs:
        with np.load(U/job/"fits.npz") as f:
            for key,r in read(job,"scores").items():
                if not key.startswith(prefix):
                    continue
                labels.append(job+"/"+key)
                y = f[key+"_y"]
                view = next(v for v in ("full","native","means","sing")
                            if key.startswith(prefix+v))
                train = sample(view,True,shifted)
                np.testing.assert_allclose(list(train.costs(y).values()),list(r["chi"].values()),atol=1.e-6)
                planets.append(y/contamination(np.array(r["p"]),3400))
    results = {}
    for rule in ("Three","Transfer"):
        rows = []
        for n in (96,192):
            fields = []
            for k in BANDS:
                noise = rule if k=="MIRI" else "Three"
                _,s,w,z = predict(k,None,n,noise,planets=np.array(planets),shifted=shifted)
                cdf = (np.exp(w)*ndtr(z)).sum(1)
                fields.extend([s,cdf])
            _,a,_,b = fields
            z = combine_pvalues([1.-a,b],method="stouffer",axis=0).statistic
            fields.extend([z,2*norm.sf(abs(z))])
            rows.append(np.column_stack(fields))
        np.testing.assert_allclose(*rows,atol=1.e-5,rtol=0.)
        results[rule] = dict(zip(labels,rows[-1].tolist(),strict=True))
        print(rule,len(labels),abs(rows[0]-rows[1]).max(),flush=True)
    dest.with_name("bands.json").write_text(json.dumps(results,allow_nan=False))
    dest.write_text(json.dumps(dict(summary="Forecast F444W log density and CDF, MIRI log density and CDF, signed contrast and two-sided tail. Planets fixed at training fits.")))


if __name__=="__main__":
    if sys.argv[1]=="single":
        single(sys.argv[2])
    elif sys.argv[1]=="score":
        score(*sys.argv[2:])
    else:
        fit(*sys.argv[1:])
