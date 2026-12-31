"""One likelihood per resolution, with analytic detector and epoch calibration."""
import numpy as np
import jax.numpy as jnp
from scipy import sparse
from scipy.linalg import solve_triangular, cholesky

from contrast import operators, push
from atmosphere import illuminate, F_INDEX, load_band
from response import DEPTH
from trial import WORK, read, digest

ARMS = ("B", "N", "BS", "NS", "BSM", "NSM")
OFFSET = 200.


def measure(b, noise="design", field="y"):
    path = WORK / DEPTH[b]
    info = read(path / "checks.json")
    if digest(path / "depth.npz") != info["sha256"]:
        raise ValueError("Unverified observation")
    with np.load(path / "depth.npz") as f:
        d = dict(f)
    d["y"] = d[field]
    # Round training first-difference inflation up, and add an LRS-only floor.
    scale = {"G": np.array([1.03, 1.09]), "S": np.array([1.01]), "M": np.array([1.])}[b]
    k = scale[d["det"]-1]
    floor = 300. if b == "M" else 0.
    d["sigma"] = np.hypot(k*d["sigma"], floor)
    d["covariance"] *= np.outer(k, k)
    d["covariance"][np.diag_indices(len(k))] += floor**2
    c = d["covariance"]
    if noise == "diagonal":
        c = np.diag(np.diag(c))
    elif noise == "double":
        c = c*4.
    elif noise == "long":
        mask = d["det"][:, None] == d["det"]
        c += .1*np.outer(d["sigma"], d["sigma"])*mask*np.exp(-abs(np.subtract.outer(d["pixel"], d["pixel"]))/30.)
    elif noise == "raw":
        c = (c-np.eye(len(k))*floor**2)/np.outer(k, k)
    elif noise != "design":
        raise KeyError(noise)
    d["covariance"] = c
    return d


def pieces(b, d, resolution=300, phase=0.):
    r = dict(G=resolution, S=150, M=55)[b]
    for det in np.unique(d["det"]):
        cols = np.where(d["det"] == det)[0]
        sl = slice(cols[0], cols[-1]+1)
        if not np.all(d["det"][sl] == det):
            raise ValueError("Noncontiguous detector ordering")
        x = {k: d[k][sl] for k in ("wave", "det", "pixel", "sigma")}
        a, h = operators(x, r, phase if b == "G" else 0.)
        yield sl, a, h


def transform(a, c, xp=np):
    # Gaussian offset integrated exactly. The fixed normalization cancels
    # between gas hypotheses evaluated on the same data vector.
    l = cholesky((a @ c) @ a.T + OFFSET**2, lower=True)
    inv = solve_triangular(l, np.eye(len(l)), lower=True)
    return xp.asarray(inv @ a)


def marginal(x, xp):
    """Three whitened rows for mean residual and two calibration tangents."""
    mean, a, b = x
    aa, ab, bb = 1.+a@a, a@b, 1.+b@b
    za, zb = mean@a, mean@b
    det = aa*bb-ab*ab
    return -.5*(mean@mean-(bb*za**2+aa*zb**2-2.*ab*za*zb)/det+xp.log(det))


def likelihood(b, d, resolution=300, phase=0., xp=jnp):
    mapping = []
    arrays = []
    for sl, a, h in pieces(b, d, resolution, phase):
        c = d["covariance"][sl, sl]
        matrices = [a]
        if b == "G":
            matrices.append(sparse.eye(len(c), format="csr"))
        mapping.append(sl)
        arrays.append(tuple(transform(mat, c, xp) for mat in matrices))

    def log_l(photons, args):
        y, mats = args
        centered = xp.concatenate(((photons[0]-y)[None], photons[1:]), axis=0)
        values = 0.
        for sl, matrices in zip(mapping, mats, strict=True):
            values += xp.stack([marginal(centered[:, sl] @ w.T, xp) for w in matrices])
        return values
    return log_l, (xp.asarray(d["y"]), tuple(arrays))


def experiment(job="pack1", thin=2, verify=True):
    bands, inputs = [], []
    for b in "GSM":
        (_, _, forward), data = load_band(b, job, thin, verify=verify)
        fun, args = likelihood(b, measure(b))
        bands.append((forward, fun, F_INDEX[b]))
        inputs.append((data, args))

    def loglik(p, inputs):
        terms = []
        for (f, l, i), (data, args) in zip(bands, inputs, strict=True):
            photons = illuminate(f(p, data), data[-1], p[9], p[i])
            terms.append(l(photons, args))
        g, s, m = terms
        return jnp.concatenate((g, g+s, g+s+m))
    return loglik, tuple(inputs)


def calibration(y, c, pred):
    """Posterior of standardized offset, pixel shift and log LSF width."""
    l = cholesky(c, lower=True)
    design = np.column_stack((np.full(len(y), OFFSET), pred[1:].T))
    w = solve_triangular(l, design, lower=True)
    r = solve_triangular(l, y-pred[0], lower=True)
    cov = np.linalg.inv(np.eye(3)+w.T @ w)
    return cov @ (w.T @ r), cov, design
