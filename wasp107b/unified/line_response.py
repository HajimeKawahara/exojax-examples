"""Check two fixed methane contrasts over the crossed atmospheric controls."""
import json
import os
import sys
from pathlib import Path

import numpy as np

from detail import conditional, U
from hulls import support
from orthogonal import clean
from response_power import VARIANTS, STARS, read


def run(weak=False):
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    names,w,c,_,_ = clean(obs,op)
    bank = read("uWeakBulk" if weak else "uFixedBulk","manifest")["CH4"]
    expected = [np.log10(3.e-8),-7.,-30.] if weak else [-6.14,-6.03,-30.]
    np.testing.assert_allclose(bank["values"],expected)
    keys = bank["names"]
    p = np.array([read(j,"scores")[key]["p"] for j,key in
                  [name.split("/") for name in keys]])
    ref = read("uLinePoints","tests")
    raw = dict(np.load(U/("uWeakShift" if weak else "uShiftBatch")/"forecasts.npz"))
    records = {}
    for i in (3,9):
        assert names[i] in ("CH4","CH4Only")
        h = w[i]
        y = h@obs.data
        group = {}
        for tag in VARIANTS:
            ratios = raw[tag][obs.mask]
            star = np.c_[np.ones(len(h)),1.+.05*(ratios-1.)]
            mix = ratios[:,STARS.index(3400)]-1.
            groups = {}
            for a,models in zip(bank["values"],np.split(raw[tag+"_CH4"][:,obs.mask],3),strict=True):
                stats = []
                for j,m in enumerate(models):
                    f = p[j,15]
                    assert abs(f)<=.0500001
                    fitted = y-h@(m*(1.-min(f,0.)*mix)/(1.+max(f,0.)*mix))
                    if a==p[j,6] and tag=="base":
                        np.testing.assert_allclose(fitted,ref["tests"][keys[j]]["z"][i],atol=1.e-6)
                    low = support(h*m,star,star)
                    high = support(-h*m,star,star)
                    assert y-low.upper<=fitted+1.e-7 and y+high.upper>=fitted-1.e-7
                    stats.append([fitted,y-h@m,y-low.upper,y-low.value,y+high.value,y+high.upper])
                groups[str(a)] = stats
            group[tag] = groups
        records[names[i]] = group
    doc = dict(names=keys,values=bank["values"],threshold=ref["threshold"],records=records,
               fields=["fitted_coverage","quiet","lower_bound","low_feasible","high_feasible","upper_bound"])
    out.with_name("ranges.json").write_text(json.dumps(doc))
    out.write_text(json.dumps(dict(summary="Methane residuals under the available stellar and response configurations. Bounds on specified projections with the original errors.")))


if __name__=="__main__":
    run(sys.argv[1:]==["weak"])
