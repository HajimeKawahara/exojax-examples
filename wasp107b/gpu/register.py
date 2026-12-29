"""Create a frozen, numerical experiment for both regions, without any test data."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr
from criteria import LEVEL, NTEST, rate
from forecast import ROOT, forecasts, MODELS
from falsify import design, decision
from power import simulate, interval_sample
from noise import chunks
from observations import inputs, total, Conditional


def time_tails(x,seed,n):
    """Synchronized sign flips of time blocks as a sensitivity check on the Gaussian tails."""
    g = inputs()
    c = total(g,"correlated")
    cond = Conditional(g,c,x["mask"])
    a = x["axes"]@x["w"]
    op = -a@cond.gain@g["b"]
    op[:,x["mask"]] += a
    data = np.load("work/noise2/scores.npz")
    residual = op@data["score"]
    extra = op@(c-g["cov"]+data["shared"]@data["shared"].T)@op.T
    rng = np.random.default_rng(seed)
    m = x["projected"][0]
    location = m[0,0]+x["translations"][0,:,0].min()
    result = {}
    for length in (1,10,20,40,80):
        b = chunks(residual,length)
        y = interval_sample(extra,n,rng)
        for k in range(0,n,10000):
            rows = y[k:k+10000]
            signs = 2.*rng.integers(2,size=(len(rows),b.shape[1]),dtype=np.int8)-1.
            rows += signs@b.T
        z = rng.standard_normal((n,x["modes"].shape[-1]))
        def draw(i):
            return y+z@(x["axes"]@x["modes"][0,i]).T
        item = dict(reject=rate(draw(0)[:,0]+location<x["lo"][0]))
        for i,key in enumerate(("null","smooth")):
            upper = m[i-2,2]+x["off_e"][0,i,:,2].max()
            item[key] = rate(draw(i+1)[:,2]+upper>x["limit"][2])
        result[length] = item
    return result


def rejection(x,order):
    """Integrate the two control vetoes, conditioning the signed statistic on both."""
    nodes,weights = leggauss(order)
    a,b = x["lo"][3:],x["hi"][3:]
    c = .5*(a+b)+.5*(b-a)*nodes[:,None]
    z = np.stack(np.meshgrid(*c.T),axis=-1).reshape(-1,2)
    area = np.outer(weights,weights).ravel()*np.prod(.5*(b-a))
    values = []
    for j,V in enumerate(x["cov"]):
        A = x["axes"][[0,1,3,4]]
        cov = A@V@A.T
        inv = np.linalg.inv(cov[2:,2:])
        slope = cov[:2,2:]@inv
        sd = np.sqrt((cov[:2,:2]-slope@cov[2:,:2]).diagonal())
        m = x["projected"][j,1:5,None]+x["translations"][j,None]
        diff = z-m[:,:,None,3:]
        density = np.exp(-.5*np.sum((diff@inv)*diff,axis=-1))*np.sqrt(np.linalg.det(inv))/(2.*np.pi)
        tail = ndtr((x["lo"][:2]-m[:,:,None,:2]-diff@slope.T)/sd)
        values.append(np.einsum("ijqa,ijq,q->ija",tail,density,area))
    return np.array(values)


def worst_case(x):
    v = rejection(x,48)
    change = float(abs(v-rejection(x,32)).max())
    assert change<1.e-10
    answer = dict(quadrature_change=change)
    for axis,key in enumerate(("optimized","halves")):
        j,k,h = np.unravel_index(v[...,axis].argmin(),v.shape[:-1])
        answer[key] = dict(noise=x["variants"][j],rival=x["names"][1+k],shift=x["shift_names"][h],
                           power=v[j,k,h,axis],both=v[j,k,h].tolist())
    return answer


def support(x,seed,n):
    A = x["axes"]
    rng = np.random.default_rng(seed)
    # Include every likelihood and containment veto when estimating support.
    # Reuse each draw for the four rival states and the preferred state.
    full = np.vstack([A,x["lr"].reshape(-1,A.shape[1])])
    nested = {}
    for index in (0,len(x["variants"])-1):
        error = interval_sample(full@x["cov"][index]@full.T,n,rng)
        results = {}
        for k,name in enumerate(x["names"][:5]):
            y = error+full@x["loc"][index,k]
            lr = y[:,5:].reshape(n,*x["bias"].shape)-x["bias"]
            flags = decision(x,y[:,:5],lr)
            assert np.all(~flags["support"] | flags["line"])
            assert not np.any(flags["reject"] & flags["support"])
            results[name] = {field:rate(values) for field,values in flags.items()}
        nested[x["variants"][index]] = results
        del error,lr,y
    return nested


def build(mode):
    assert mode in ("pilot","preview","rehearsal","register")
    pilot = mode=="pilot"
    if mode in ("rehearsal","register"):
        validation = json.loads((ROOT/"superfineIso/check.json").read_text())
        assert validation["passed"] and validation["maximum"]<.3
        assert len(validation["states"])==14
    dest = Path(os.environ["MCEG_RESULT"])
    targets,metrics = {},{}
    seed = {"pilot":10728,"preview":993004,"rehearsal":380799,"register":1072541}[mode]
    for i,gas in enumerate(MODELS):
        x = forecasts(gas,pilot,mode=="preview")
        report = design(x)
        print(gas,report["selected"],report["critical"],report["support"],flush=True)
        np.savez(dest.with_name(gas+".npz"),**x)
        verify = simulate(x,seed+i,NTEST)
        verify["nested"] = support(x,seed+i+10000000,NTEST)
        verify["vetoed"] = worst_case(x)
        verify["sign_flips"] = time_tails(x,seed+i+20000000,NTEST)
        verify["checks"]["block_tails"] = bool(max(v["hi"] for rows in verify["sign_flips"].values()
                                                  for v in rows.values())<=LEVEL)
        print(gas,verify["checks"],verify["adversarial"],flush=True)
        targets[gas] = dict(design=report,validation=verify)
        metrics[gas+"_line"] = dict(value=float(x["limit"][2]),unit="contrast")
        metrics[gas+"_refute"] = dict(value=float(x["lo"][0]),unit="contrast")
        metrics[gas+"_power"] = dict(value=verify["adversarial"]["optimized"]["reject"]["estimate"],
                                    unit="probability")
    valid = all(all(t["validation"]["checks"].values()) for t in targets.values())
    for label,axis in (("min_power","optimized"),("baseline_min_power","halves")):
        value = min(t["validation"]["vetoed"][axis]["power"] for t in targets.values())
        metrics[label] = dict(value=float(value),unit="probability")
    bound = max(max(t["validation"]["exact_size_bound"]["reject"]) for t in targets.values())
    metrics["false_rejection_rate"] = dict(value=float(bound),unit="probability upper bound")
    dest.with_name("rules.json").write_text(json.dumps(dict(valid=valid,mode=mode,targets=targets),indent=2))
    if mode=="register":
        assert valid
    summary = ("Joint conditional forecasts fixed. Verify MCEG before access." if mode=="register"
               else "Synthetic test rehearsal only. Check calibration and numerical assumptions.")
    dest.write_text(json.dumps(dict(summary=summary,metrics=metrics)))


if __name__=="__main__":
    build(sys.argv[1])
