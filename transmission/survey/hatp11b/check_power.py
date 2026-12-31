"""Check batched refits against direct independent likelihood calls."""
import numpy as np
from scipy.special import logsumexp

from atmosphere import START, illuminate
from likelihood import likelihood, marginal
from injections import Pairs, fixtures
from power import setup, evaluate, accumulate, contrast
from predict import geometry, joint_score
from trial import OUT, save


def main():
    truth = Pairs()
    arrays = dict(zip("gsv", truth.sample(410506, "minimum", 2)))
    mats = setup(truth.data, arrays)
    names = ["reference", "omitH2O", "omitCO2", "gradient", "methane", "variable"]
    p = np.tile(START, (len(names),1))
    p[:,9] = np.linspace(220.,1470.,len(names))
    p[:,10] = np.linspace(.01,.16,len(names))
    p[:,11] = np.linspace(.19,.04,len(names))
    base = np.linspace(-3., 0., len(names))
    cols = [fixtures(b) for b in "GS"]
    planets = [np.stack([c[name] for name in names]) for c in cols]
    colors = [c["colors"] for c in cols]
    fresh = np.full(len(p), .1)
    def calc(sl):
        return evaluate(mats, p[sl], base[sl], [x[sl] for x in planets], colors, fresh[sl], batch=3)
    mass = calc(slice(None))
    compare = accumulate(calc(slice(None,3)), calc(slice(3,None)))
    np.testing.assert_allclose(mass, compare, rtol=0., atol=1.e-8)
    quad = evaluate(mats, p, base, planets, colors, None, batch=3)
    delta, integrated = [], []
    for j in range(2):
        ll = []
        for b, cubes, color in zip("GS", planets, colors):
            d = dict(truth.data[b], y=arrays[b.lower()][j])
            fn, inputs = likelihood(b,d,xp=np)
            f = [fn(illuminate(x,color,par[9],par[10 if b=="G" else 11], np), inputs)
                 for x,par in zip(cubes,p,strict=True)]
            ll.append(np.stack(f))
        mixed = np.column_stack((ll[0], ll[0]+ll[1]))+base[:,None]
        post = np.exp(mixed-logsumexp(mixed, axis=0))
        np.testing.assert_allclose(np.log((post*post).sum(0)), mass[:,0,j,1]-2.*mass[:,0,j,0], atol=1.e-7)
        scores = joint_score(arrays["v"][j], geometry(truth.data["G"],"H"),
                             planets[0],p[:,9],colors[0],mixed,order=1)
        delta.append(scores["delta"][-1])
        direct = joint_score(arrays["v"][j], geometry(truth.data["G"],"H"),
                             planets[0],p[:,9],colors[0],mixed,order=6)
        integrated.append(direct["delta"][-1])
    err = float(np.max(abs(np.asarray(delta)-contrast(mass))))
    err6 = float(np.max(abs(np.asarray(integrated)-contrast(quad))))
    if max(err,err6) > 1.e-7:
        raise AssertionError((err,err6))
    print("batched delta errors", err, err6)
    save(OUT / "refits.json", dict(error_nat=err, gl6_nat=err6, cases=names, simulations=len(delta)))


if __name__ == "__main__":
    main()
