"""Decompose fixed training forecasts on matched data after the registered test."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr
from scipy.stats import chi2

from forecast import read, ROOT, NOISE
from observations import inputs, matched, means, Observation, total
from pairs import PRIMARY, power


def comparison(d2,gain):
    d = np.sqrt(max(d2,0.))
    z = gain/d if d>1.e-8 else 0.
    return dict(d=d,gain=gain,z=z,against_a=ndtr(z-.5*d),against_b=ndtr(-z-.5*d),
                power=power(d),amplitude=.5+z/d if d>1.e-8 else None)


def decomposition(raw,compressed,forecasts,pairs):
    x = np.column_stack(list(forecasts.values()))
    names = list(forecasts)
    z = [obs.white(obs.data[:,None]-obs.observe(x)) for obs in (raw,compressed)]
    n = len(z[0])-len(z[1])
    q = np.stack([np.sum(r*r,axis=0) for r in z])
    extra = q[0]-q[1]
    rows,report = {},{}
    for name,a in zip(names,extra):
        rows[name] = dict(q=a,rank=n,tail=2.*min(chi2.cdf(a,n),chi2.sf(a,n)))
    for a,b in pairs:
        i,j = names.index(a),names.index(b)
        d = np.array([np.sum((r[:,i]-r[:,j])**2) for r in z])
        gain = .5*(q[:,j]-q[:,i])
        assert d[0]>=d[1]-1.e-7
        report[a+"-"+b] = dict(native=comparison(d[0],gain[0]),
                               compressed=comparison(d[1],gain[1]),
                               additional=comparison(d[0]-d[1],gain[0]-gain[1]))
    return dict(absolute=rows,contrasts=report)


def run(source):
    dest = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    y = np.load(ROOT/source/"released.npy")
    np.testing.assert_allclose(g["b"]@y,g["u"],atol=2.e-7,rtol=0.)
    precise = read("superfineIso/depths.npz")
    trial = read("isoMeans/fits.npz")
    coarse = {k[:-2]:v for k,v in trial.items() if k.endswith("_y")}
    contrasts = list(PRIMARY.values())+[("uniform",k) for k in precise if k not in ("uniform","COcap")]
    contrasts += [("CH4step","CH4step_without_CH4"),("CH4step","uniform")]
    others = [("uniform",k) for k in coarse if k!="uniform"]
    table = {}
    for setting in NOISE:
        c = total(g,setting)
        for cut in (0.,.99):
            k = setting+("_strict" if cut else "")
            bins,cols = matched(g,cut)
            raw = Observation(y,c,g["wave"],mask=cols)
            lower = means(g,c,bins)
            table[k] = dict(direct=decomposition(raw,lower,precise,contrasts),
                            retrieval=decomposition(raw,lower,coarse,others))
    metrics = {}
    for label,value in table["correlated"]["direct"]["contrasts"].items():
        print(label,"gain",*[round(value[k]["gain"],3) for k in ("compressed","additional","native")])
        metrics[label] = dict(value=value["additional"]["gain"],unit="nat")
    dest.with_name("conditional.json").write_text(json.dumps(table,indent=2))
    dest.write_text(json.dumps(dict(summary="Exploratory log likelihood increments at fixed compressed forecasts. Only the registered regions are validation.",
                                    metrics=metrics)))


if __name__=="__main__":
    run(sys.argv[1])
