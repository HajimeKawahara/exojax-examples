"""Compare two repeat designs on identical atmospheric backgrounds."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

from detail import conditional, U
from orthogonal import clean, line_pairs
from passbands import layout
from repeat_line import plan, power, read, SIZE
from response_power import VARIANTS
from return_domain import limits_for


def cuts(limit,score,sd):
    if limit>=score:
        return {}
    results = {}
    rng = np.random.default_rng(684955)
    for amount in (1.,.5):
        repeat = limit+amount*(score-limit)
        d = (repeat-limit)/sd
        a = plan(d,rng)
        tests = {}
        for rho in (0.,.01,.05):
            n = a["counts"][str(rho)] if rho else a["n"]
            if n is None:
                assert power(d/np.sqrt(rho))<=.81
                continue
            def sigma(k):
                return sd*np.sqrt(rho+(1.-rho)/k)
            under = repeat+norm.ppf(SIZE)*sigma(n)
            over = limit-norm.ppf(SIZE)*sigma(n)
            p = power((repeat-limit)/sigma(n))
            np.testing.assert_allclose([norm.cdf((under-limit)/sigma(n)),
                                        norm.sf((over-repeat)/sigma(n))],p)
            assert p>=.81 and (n==1 or power((repeat-limit)/sigma(n-1))<.81)
            tests[str(rho)] = dict(n=n,under=under,over=over,power=p)
        results[str(amount)] = dict(target=repeat,plan=a,tests=tests)
    return results


def run(*refs):
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    names,V,c,*_ = clean(obs,op)
    keys,W = line_pairs(obs,names,V,c)
    h = W[keys.index("H2O-CH4")]
    np.testing.assert_allclose(op.bins@obs.cov@h,0.,atol=1.e-7)
    np.testing.assert_allclose(h@obs.cov@h,1.,atol=1.e-8)
    score = float(h@obs.data)
    noise = read("uPairNoise96","sensitivity")
    np.testing.assert_allclose(noise["coefficients"]@V[:8],h,atol=1.e-8)
    sd = max(noise["unconditional"].values())
    old = read("uReturn","return")
    np.testing.assert_allclose(V[3]@obs.data,old["score"],atol=1.e-7)
    assert names[3]=="CH4"
    with np.load(U/"uReturn/filter.npz") as f:
        np.testing.assert_array_equal(f["wave"],obs.wave)
        np.testing.assert_allclose(f["weights"],V[3],atol=1.e-9)
    groups = {}
    for src,shift in (("uWeakBulk","uWeakShift"),("uFixedBulk","uShiftBatch")):
        labels = read(src,"manifest")["CH4"]["values"]
        with np.load(U/shift/"forecasts.npz") as spectra:
            for v in VARIANTS:
                for label,y in zip(labels,np.split(spectra[v+"_CH4"],3),strict=True):
                    assert len(y)==28
                    r = [-limits_for(k,y,spectra[v],obs.mask) for k in (V[3],-h)]
                    z = np.array([x.max(axis=0) for x in r])
                    entry = groups.setdefault(str(label),{})
                    if v in entry:
                        np.testing.assert_allclose(z,entry[v],atol=1.e-6)
                    entry[v] = z.tolist()
    for key,signals in groups.items():
        np.testing.assert_allclose(np.array(list(signals.values()))[:,0,0].max(),
                                   -old["predictions"][key][0],atol=1.e-6)
    high = max(v[1][0] for r in groups.values() for v in r.values())
    fixed = cuts(high,score,sd)
    print("score, scale, 28 backgrounds",score,sd,high,flush=True)
    ix = layout()[0]["G395H"]
    colors = np.load(U/"uIP/stellar.npz")["ratios"][ix]
    limits,report = {},{}
    for job in refs:
        meta = read(job,"reference")
        with np.load(U/job/"draws.npz") as f:
            y = f["y"][:,ix]
            upper = -limits_for(-h,y,colors,obs.mask)
            np.testing.assert_allclose(upper[:,2],y[:,obs.mask]@h,atol=1.e-8)
            assert np.all(np.diff(upper,axis=1)<=1.e-7)
            limits[job] = upper
            w = np.exp(f["lw"])
            peak = int(upper[:,1].argmax())
            probs = w.T@(upper>=score)
            report[job] = dict(n=len(y),maximum=upper.max(0).tolist(),case=peak,
                feasible=upper[peak].tolist(),planet=f["p"][peak].tolist(),
                weights=w[peak].tolist(),views=meta["labels"],above=probs.tolist())
            print(job,len(y),upper.max(0),flush=True)
            high = max(high,upper[:,0].max())
    np.savez_compressed(out.with_name("bounds.npz"),**limits)
    np.savez(out.with_name("filter.npz"),wave=obs.wave,weights=h)
    data = dict(score=score,scale=sd,groups=groups,tests=fixed,
        reference=report,limit=high,combined=cuts(high,score,sd))
    out.with_name("repeat.json").write_text(json.dumps(data,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Paired line test for future transits. Check atmospheric and stellar confounding before interpreting repeat counts.")))


if __name__=="__main__":
    run(*sys.argv[1:])
