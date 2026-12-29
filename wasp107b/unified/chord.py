"""Challenge detector statistics with active flux inside the response."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

from detail import conditional, U
from hulls import support
from illumination import pixels, planets, response, star, Sulfur
from response import TEMPS
from response_power import VARIANTS, read
from robust import plan


def counts(nu,y,name,order,n):
    light = dict(np.load(U/"uStar/light.npz"))
    high = dict(np.load(U/"uHiStar/light.npz"))
    args,v,dt,wave = pixels(nu,variant=name,order=order,count=n)
    total = np.zeros((len(args[1]),y.shape[1],2*len(TEMPS)))
    hot = star(4400)
    np.testing.assert_array_equal(hot[0],high["w"])
    np.testing.assert_allclose(hot[1],high["f4400"],rtol=1.e-12,atol=0.)
    for a,r,w in zip(dt,v,wave,strict=True):
        op = response(*args,[r],[1.],np.ones((1,len(nu)))).matrix()
        quiet = np.interp(w,*hot)
        # Preserve the reference illumination while changing the active colors.
        def flux(t):
            return np.interp(w,light["w"+str(t)],light["f"+str(t)])
        base = flux(4400)
        for j,t in enumerate(TEMPS):
            f = quiet if t==4400 else quiet*(flux(t)/base)
            total[:,:,j] += a*(op@(y*f[:,None]))
            f = np.interp(w,high["w"],high["f"+str(t)])
            total[:,:,j+len(TEMPS)] += a*(op@(y*f[:,None]))
    return np.split(total/total[:,0,TEMPS.index(4400)][:,None,None],2,axis=2)


def evaluate(weights,colors,quiet,blocked=None):
    disk = 1.+.05*(colors-1.)
    ranges = []
    for i,p in enumerate(quiet.T):
        chord = disk if blocked is None else 1.+.05*(blocked[:,i]/p[:,None]-1.)
        bounds = []
        for sign in (-1.,1.):
            s = support(sign*weights*p,disk,chord)
            bounds.append(sign*s.upper)
        ranges.append(bounds)
    return np.array(ranges)


def run(mode):
    dest = Path(os.environ["MCEG_RESULT"])
    engine = Sulfur()
    nu = np.asarray(engine.arts[0].nu_grid)
    labels,_,_,columns = zip(*planets(engine,[0.]))
    y = np.column_stack([np.ones(len(nu)),*columns])
    assert len(labels)==12
    obs,op = conditional()
    m = obs.mask
    h = {"CH4":np.load(U/"uReturn/filter.npz")["weights"]}
    test = read("uReturn","return")["tests"]["all1.0"]["cutoffs"]["0.0"]
    ref,idx,old = {},{},{}
    for side in ("Top","Bottom"):
        job = "uCO"+side
        sets = read(job+"Time","choices")
        ids = [labels.index(k.split("/")[1]) for k in sets["A"]+sets["B"]]
        old[side] = (dict(np.load(U/(job+"Mask")/"forecasts.npz")),ids)
        plans = read(job+"Response","plans")
        for k,z in np.load(U/(job+"Response")/"weights.npz").items():
            tag = side+k
            h[tag] = z if k=="native" else op.bins.T@z
            ref[tag],idx[tag] = plans[k],ids
    for z in h.values():
        np.testing.assert_allclose(z@obs.cov@z,1.,atol=1.e-7)
    stellar = dict(np.load(U/"uWeakShift/forecasts.npz"))
    records,checks = {},{}
    assert mode in ("all","fine")
    for variant in (VARIANTS if mode=="all" else ["base"]):
        order,n = (5,9) if mode=="all" else (10,21)
        bank,resolved = counts(nu,y,variant,order,n)
        np.testing.assert_allclose(bank[:,:,TEMPS.index(4400)],resolved[:,:,TEMPS.index(4400)],atol=1.e-6,rtol=0.)
        quiet = bank[:,1:,TEMPS.index(4400)]
        err = max(np.max(abs(data[variant]-quiet[:,ids])) for data,ids in old.values())
        if mode=="all":
            assert err<1.e-5,err
        else:
            quiet = counts(nu,y,"base",5,9)[0][:,1:,TEMPS.index(4400)]
            for data,ids in old.values():
                np.testing.assert_allclose(data[variant],quiet[:,ids],atol=1.e-5,rtol=0.)
        original = stellar[variant][m]
        checks[variant] = dict(error=err,color=np.max(abs(bank[m,0]-original)),
                               high_color=np.max(abs(resolved[m,0]-original)))
        for treatment,disk,q,b in (("original",original,quiet[m],None),
                                   ("inside",bank[m,0],bank[m,1:,TEMPS.index(4400)],bank[m,1:]),
                                   ("resolved",resolved[m,0],resolved[m,1:,TEMPS.index(4400)],resolved[m,1:])):
            for k,z in h.items():
                values = evaluate(z,disk,q,b)
                if k in idx:
                    a,c = np.split(values[idx[k]],2)
                    result = [a[:,0].min(),c[:,1].max()]
                else:
                    result = [values[:,0].min(),values[:,1].max()]
                records.setdefault(k,{}).setdefault(treatment,{})[variant] = result
        print(variant,err,checks[variant]["color"],flush=True)

    rng = np.random.default_rng(77056)
    results = {}
    for k,v in records.items():
        results[k] = {}
        for treatment,rows in v.items():
            a,b = np.array(list(rows.values())).T
            low,high = a.min(),b.max()
            stats = dict(low=low,high=high)
            if k=="CH4":
                stats["size"] = norm.cdf((test["below"]-low)/test["sd"])
            else:
                r = ref[k]
                if mode=="all" and treatment=="original":
                    np.testing.assert_allclose([low,high],[r["min_A"],r["max_B"]],atol=1.e-6,rtol=0.)
                stats["gap"] = low-high
                if low>high:
                    stats["plan"] = plan((low-high)/max(r["sd"].values()),rng)
                sd = max(r["sd"].values())/np.sqrt(r["worst"]["n"])
                stats["original_size"] = [norm.sf((r["cut_A"]-high)/sd),norm.cdf((r["cut_B"]-low)/sd)]
                stats["original_power"] = [norm.sf((r["cut_A"]-low)/sd),norm.cdf((r["cut_B"]-high)/sd)]
            results[k][treatment] = stats
    dest.with_name("effects.json").write_text(json.dumps(dict(cases=labels,mode=mode,checks=checks,
                                             bounds=records,results=results),allow_nan=False))
    dest.write_text(json.dumps(dict(summary="Fixed CO contrasts and methane return score with velocity-specific stellar ratios inside each pixel. Twelve fitted backgrounds.")))


if __name__=="__main__":
    run(*sys.argv[1:])
