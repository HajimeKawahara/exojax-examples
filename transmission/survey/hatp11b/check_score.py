"""Compare the operational scorer with explicit Gaussian mixtures."""
import numpy as np
from scipy.linalg import block_diag
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from atmosphere import illuminate
from contrast import operators
from injections import Pairs, NULLS, STRENGTHS, EXTRA
from predict import geometry, joint_score
from trial import OUT, save


def main():
    rng = np.random.default_rng(11041053)
    det = np.repeat([1, 2], [25, 30])
    pix = np.r_[np.arange(25), np.arange(15), np.arange(16,31)]
    n = len(det)
    w = np.where(det == 1, 3., 4.)+.00068*pix
    scale = rng.uniform(50., 200., n)
    cov = np.diag(scale**2)+np.where(det[:,None] == det, 18.**2, 0.)
    d = dict(wave=w, sigma=scale, covariance=cov, det=det, pixel=pix)
    geom = geometry(d, "H")
    y = rng.normal(3400., scale)
    planet = rng.normal(size=(6, 3, n))*[1.]
    planet[:, 0] = 3300.+35.*planet[:, 0]
    temp = rng.uniform(200.,1500.,6)
    colors = rng.uniform(.1,.95,size=(3,5,n))
    colors[1:] *= .02
    weights = rng.normal(size=(6,4))
    weights[:,1] = weights[:,0]
    scores = joint_score(y, geom, planet, temp, colors, weights)
    assert np.all(scores["delta"][:,0] == 0.)
    # Full dense joint covariance including both independent detector calibrations.
    _, h = operators(d)
    ref = []
    x, q = np.polynomial.legendre.leggauss(6)
    for p, t in zip(planet, temp, strict=True):
        l = []
        for node in x:
            pred = illuminate(p, colors, t, .1*(node+1.), np)
            m = np.vstack([pred[1:]*(det == k) for k in (1,2)])
            c = h @ (cov+m.T@m) @ h.T
            l.append(multivariate_normal.logpdf(h @ y, mean=h @ pred[0], cov=c))
        ref.append(logsumexp(l, b=q*.5))
    target = logsumexp(weights+np.array(ref)[:, None], axis=0)-logsumexp(weights, axis=0)
    error = float(abs(target-scores["logp"][-1]).max())
    assert error < 1.e-8
    # Any binwise additive constant is unobservable.
    a, _ = operators(d)
    other = joint_score(y+rng.normal(0., 1.e4, a.shape[0])[a.tocsc().indices],
                        geom, planet, temp, colors, weights)
    np.testing.assert_allclose(scores["logp"], other["logp"], rtol=0., atol=1.e-9)
    for offset in (-8,8):
        for fixed, shifted in zip(geometry(d,"H",offset,True), geometry(d,"H",offset), strict=True):
            np.testing.assert_array_equal(fixed.matrix, shifted.matrix)
            np.testing.assert_array_equal(fixed.dest, shifted.dest)
            assert np.all(pix[shifted.dest]-pix[shifted.source] == offset)
    sim = Pairs()
    norms = {}
    for case in (*NULLS,*STRENGTHS,*EXTRA):
        g, s, val = sim.sample(11041053, case, 2, noisy=False)
        for y in [g, s, val]:
            assert np.isfinite(y).all()
        norm = [float(np.linalg.norm(sim.metric.whiten(sim.h @ y[0]))) for y in (g, val)]
        if case in STRENGTHS:
            np.testing.assert_allclose(norm, STRENGTHS[case], atol=1.e-9)
        if case == "flat":
            assert max(norm) < 1.e-9
        norms[case] = norm
    print(error, norms)
    save(OUT / "validation.json", dict(dense_log_score_error=error, identical=0., norms=norms))


if __name__ == "__main__":
    main()
