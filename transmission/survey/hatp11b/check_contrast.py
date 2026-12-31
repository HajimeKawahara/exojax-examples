"""Independent ellipsoid, rank and sampling checks for the repeat-visit design."""
import numpy as np
from scipy.linalg import block_diag
from scipy.stats import multivariate_normal
from contrast import Normal, displacement, operators, push
from trial import OUT, save


rng = np.random.default_rng(411002)
det = np.repeat([1, 2], [25, 27])
pix = np.r_[np.arange(14), np.arange(15, 26), np.arange(27)]
w = np.where(det == 1, 3., 4.) + .00068*pix
data = dict(wave=w, pixel=pix, det=det, sigma=rng.uniform(1., 3., len(w)))
z = rng.normal(size=(len(w)+2, 4))
c = z @ z.T + np.diag(np.r_[data["sigma"]**2, 1., 2.])
y = rng.normal(size=len(c))
m = rng.normal(size=(3, len(c)))
p = np.array([.2, .15, .65])
tests = []
for r, phase in ((300, 0.), (300, .5), (100, 0.), (600, 0.)):
    a, h = (x.toarray() for x in operators(data, r, phase))
    k = len(h)
    rank = np.linalg.matrix_rank(np.vstack([h, a]))
    assert rank == len(w) and k == len(w)-len(a)
    for row in a:
        use = np.where(row != 0)[0]
        assert np.all(np.diff(pix[use]) == 1) and len(set(det[use])) == 1
    np.testing.assert_allclose(h @ h.T, np.eye(k), atol=1e-13)
    np.testing.assert_allclose(h @ np.ones(len(w)), 0., atol=1e-13)
    np.testing.assert_allclose(a.sum(axis=1), 1.)
    L = block_diag(a, np.eye(2))
    b, v = push(L, y, c)
    # Evaluate as a transformed full Gaussian with all complements integrated out.
    full = np.vstack([L, np.column_stack((h, np.zeros((k, 2))))])
    expected = full @ c @ full.T
    np.testing.assert_allclose(v, expected[:len(b), :len(b)])
    np.testing.assert_allclose(v[:-2, -2:], a @ c[:-2, -2:])
    np.testing.assert_allclose((L @ (y-m).T).T, b-(L @ m.T).T, atol=1.e-13)
    event, cov = push(h, y[:-2], c[:-2, :-2])
    pred = m[:, :-2] @ h.T
    g = Normal(cov)
    ref = np.log(sum(pp * multivariate_normal.pdf(event, mu, cov) for pp, mu in zip(p, pred)))
    score, ess = g.mixture(event, pred, np.log(p*7))
    assert abs(score-ref) < 1e-10 and 1. <= ess <= 3.
    assert score-g.mixture(event, pred, np.log(p*7))[0] == 0.
    tests.append(dict(R=r, phase=phase, means=len(a), contrasts=k, rank=int(rank),
                      abs_logpdf_error=float(abs(score-ref)), identical_delta=0.))
for step in (-8, 8):
    to, src = displacement(data, step)
    assert np.all(pix[to]-pix[src] == step) and np.all(det[to] == det[src])
save(OUT / "test.json", dict(seed=411002, n=len(w), S=2, tests=tests, shifts=[-8, 8]))
