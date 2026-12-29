"""What could an oracle distinguish on the released measurements?"""
from itertools import combinations
import json
import os
from pathlib import Path
import sys

import numpy as np

from detail import conditional
from errors import selected
from model import SCALE, START
from pairs import power, required, SIZE
from passbands import U
from solve import best, contamination


def square(x):
    return float(x@x)


def distance(y,scale,law,op):
    full = selected(law+"-full")
    a = selected(law)
    z = full.white(full.observe(y))
    visits = {k:square(z[rows]) for k,rows in full.rows.items()}
    means = selected(law+"-means")
    delta = y[a.ix["G395H"]]
    w = a.obs["G395H"]
    zz = w.observe(delta)
    bins,detail = square(op.bin_operator@zz),square(op.T@zz)
    np.testing.assert_allclose(bins+detail,square(w.white(zz)),rtol=1.e-8)
    b = means.obs["G395H"]
    np.testing.assert_allclose(bins,square(b.white(b.observe(delta))),rtol=1.e-8)
    missing = visits["G395H"]-bins-detail
    m = a.obs["MIRI"]
    red = visits["MIRI"]-square(m.white(m.observe(y[a.ix["MIRI"]])))
    assert min(missing,red)>-1.e-8
    total = square(z)
    variants = dict(full=total,primary=total-red-missing,means=total-red-missing-detail,
                    columns=detail+bins,bin_only=bins,detail=detail)
    np.testing.assert_allclose(variants["primary"],square(a.white(a.observe(y))),atol=1.e-8)
    np.testing.assert_allclose(variants["means"],square(means.white(means.observe(y))),atol=1.e-8)
    target = required(size=SIZE)
    tests = {}
    for k,q in variants.items():
        d = np.sqrt(q)
        count = int(np.ceil((target/d)**2)) if d>0. else None
        tests[k] = dict(distance=d,power=power(d),visits=count,sd_ratio=d/target)
    assert np.isclose(sum(visits.values()),total,rtol=1.e-10,atol=1.e-10)
    return dict(d2=visits,extra_columns=missing,red=red,scale=scale,tests=tests,
                power_with_constraints=power(np.sqrt(total+scale)))


def run(*items):
    dest = Path(os.environ["MCEG_RESULT"])
    _,op = conditional()
    report = {}
    for item in items:
        law,base,other,*choice = item.split("/")
        view = "noise"+law+"-full"
        key = view+"CS2+loss285+limited"
        fits = {"free":best(base,key)}
        if choice:
            label,tag = choice
            fits[label] = best(other,view+tag)
        else:
            for k in ("noCH4","fixNEMESIS","fixATMO","ceiling"):
                fits[k] = best(other,key+"+"+k)
        for s in fits.values():
            z = selected(law+"-full").residual(s.y)
            q = square(z)+square((s.p[10:12]-START[10:12])/SCALE[10:12])
            np.testing.assert_allclose(q,s.cost,atol=1.e-6,rtol=0.)
            assert s.status>0 and s.optimality<5.
        records = {}
        for i,j in combinations(fits,2):
            if (i,j) in (("fixNEMESIS","fixATMO"),) or (j=="ceiling" and i!="free"):
                continue
            a,b = fits[i],fits[j]
            prior = square((a.p[10:12]-b.p[10:12])/SCALE[10:12])
            clean = lambda s:s.y/contamination(s.p,3400)
            obs = distance(a.y-b.y,prior,law,op)
            label = i+"_"+j
            records[label] = dict(fitted=obs,quiet=distance(clean(a)-clean(b),prior,law,op),
                                  costs=[a.cost,b.cost],temperatures=[a.p[1],b.p[1]])
            print(law,label,round(obs["power_with_constraints"],4),flush=True)
        assert not report.get(law,{}).keys()&records.keys()
        report.setdefault(law,{}).update(records)
    dest.with_name("pairs.json").write_text(json.dumps(dict(results=report,size=SIZE,
                            required=required(size=SIZE))))
    dest.write_text(json.dumps(dict(summary="Gaussian power for fixed fitted states and their quiet-star spectra. Evaluate adequacy and distinguish fixed pairs from a composite test.")))


if __name__=="__main__":
    run(*sys.argv[1:])
