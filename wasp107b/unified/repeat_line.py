"""Apply the existing native filter and repeat design to a future score."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

from detail import conditional, U
from orthogonal import clean
from pairs import SIZE, power, required, sample
from robust import plan


def read(job,name):
    return json.loads((U/job/(name+".json")).read_text())


def run(*domains):
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    names,w,c,_,_ = clean(obs,op)
    assert names[3]=="CH4"
    h = w[3]
    score = h@obs.data
    np.testing.assert_allclose(op.bins@obs.cov@h,0.,atol=1.e-7)
    np.testing.assert_allclose(c[3,3],1.,atol=1.e-7)
    noise = read("uLineNoise","noise")
    assert noise["names"][3]==names[3]
    scales = {k:np.sqrt(v["cov"][3][3]) for k,v in noise["tests"].items()}
    worst = max(scales.values())
    rng = np.random.default_rng(443891)
    old = read("uLineStar","ranges")
    new = read("uWeakStar","ranges")
    assert old["names"]==new["names"] and old["fields"]==new["fields"]
    field = old["fields"].index("upper_bound")
    crosses = {}
    for bank in (old,new):
        trials = bank["records"]["CH4"]
        for r in bank["values"]:
            tag = str(r)
            z = np.array([group[tag] for group in trials.values()])
            assert z.shape==(9,28,6)
            if tag in crosses:
                np.testing.assert_allclose(crosses[tag],z,atol=1.e-6,rtol=0.)
            crosses[tag] = z
    def bounds(z):
        return [score-z[:,:,field].max(),score-z[:,:,2].min()]
    predicted = {k:bounds(z) for k,z in crosses.items()}
    result = {}
    original = min(a[0] for a in predicted.values())
    limits = dict(all=original,published=min(predicted[str(k)][0] for k in old["values"][:2]))
    if domains:
        limits["combined"] = min(original,*(read(k,"domain")["union_low"] for k in domains))
    for group,low in limits.items():
        targets = {"1.0":low-(low-score),"0.5":low-.5*(low-score)}
        if group=="combined":
            targets["originalHalf"] = original-.5*(original-score)
        for tag,mean in targets.items():
            d = (low-mean)/worst
            assert d>0.
            design = plan(d,rng)
            row = {}
            for rho in (0.,.01,.05):
                n = design["n"] if not rho else design["counts"][str(rho)]
                def sd(m):
                    return worst*np.sqrt(rho+(1.-rho)/m)
                if n is None:
                    assert d/np.sqrt(rho)<=required(SIZE,.81)
                    continue
                shift = (low-mean)/sd(n)
                assert power(shift)>=.81
                if n>1:
                    assert power((low-mean)/sd(n-1))<.81
                under = low+norm.ppf(SIZE)*sd(n)
                over = mean-norm.ppf(SIZE)*sd(n)
                np.testing.assert_allclose(norm.cdf((under-mean)/sd(n)),power(shift))
                np.testing.assert_allclose(norm.sf((over-low)/sd(n)),power(shift))
                row[str(rho)] = dict(n=n,sd=sd(n),below=under,above=over,power=power(shift),
                   null=sample(0.,SIZE,250000,rng),alternative=sample(shift,SIZE,250000,rng))
            result[group+tag] = dict(low=low,repeat=mean,plan=design,cutoffs=row)
    np.savez(out.with_name("filter.npz"),wave=obs.wave,weights=h)
    doc = dict(score=score,size=SIZE,sd=scales,predictions=predicted,tests=result)
    if domains:
        ref = read("uReturn","return")
        for label,r in ref["tests"].items():
            assert result[label]==r
        with np.load(U/"uReturn/filter.npz") as previous:
            np.testing.assert_array_equal(previous["wave"],obs.wave)
            np.testing.assert_allclose(previous["weights"],h,atol=1.e-12,rtol=0.)
        doc.update(domains=domains)
    out.with_name("return.json").write_text(json.dumps(doc,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Future native methane score compared with a repeated discrepancy. Independent current-like transits are forecasts only.")))


if __name__=="__main__":
    run(*sys.argv[1:])
