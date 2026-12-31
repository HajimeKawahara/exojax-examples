"""Depth fits, time-block noise calibration and shape-error propagation."""
import sys
import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import least_squares

from contrast import operators
from photometry import basis, baseline, estimate_white
from system import limb
from trial import WORK, OUT, read, save, digest


def shape(t, p, detector, quadratic, mask=False):
    x = baseline(t, detector, quadratic)
    j = 5+x.shape[1]
    spots = p[j:].reshape(-1, 3)
    good = np.ones(len(t), bool)
    for amp, loc, width in spots:
        if mask:
            good &= abs(t-loc) > 2.5*width
        else:
            x = np.column_stack((x, np.exp(-.5*((t-loc)/width)**2)))
    return x, good


def curves(t, p, u):
    d, dt, stretch, du, dv = p[:5]
    coef = u+p[3:5, None]
    if np.any((coef[0] < 0) | (coef[0]+coef[1] >= 1) | (coef[0]+2.*coef[1] < 0)):
        raise ValueError("Nonphysical limb coefficients")
    return basis(t, d, dt, stretch, coef)


def estimate(data, light, det, mask=False, noise=True):
    quadratic, p = bool(light["quadratic"]), light["pars"]
    t, good = light["seconds"], light["good"]
    x, keep = shape(t, p, det, quadratic, mask)
    use = keep & good
    y = data["y"][use]
    u = limb(data["wave"])
    # The multiplicative baseline is linearized at the white solution.
    j = 5+3+int(quadratic)
    scale = 1.+(x[use, :j-5] @ p[5:j])*1.e-6
    b = x[use].copy()
    b[:, :j-5] *= 1.-light["loss"][use, None]*1.e-6
    q, _ = np.linalg.qr(b)
    d = np.empty(y.shape[1])
    weights = np.zeros_like(y)
    residual = np.empty_like(y)
    for start in range(0, len(d), 96):
        i = slice(start, start+96)
        v = u[:, i]
        loss = curves(t[use], p, v)
        deriv = (curves(t[use], p-np.eye(len(p))[0]*10., v) -
                 curves(t[use], p+np.eye(len(p))[0]*10., v))*.05*scale[:, None]
        design = deriv - q @ (q.T @ deriv)
        w = design/np.sum(design**2, axis=0)
        missing = ~np.isfinite(y[:, i])
        yy = np.where(missing, light["white"][use, None], y[:, i])+loss
        # Conditional least squares on the valid timestamps by fixed-point imputation.
        for _ in range(6 if missing.any() else 1):
            delta = (w*yy).sum(axis=0)
            model = q @ (q.T @ yy)+design*delta
            yy[missing] = model[missing]
        d[i] = p[0]+delta
        residual[:, i] = yy-model
        weights[:, i] = np.where(missing, 0., w)
        weights[:, i] /= np.sum(weights[:, i]*design, axis=0)
    if not noise:
        return d
    # First-order propagation of reference shape and spot timing, without refitting flux.
    cols = [0, 1, 2, 3, 4]
    for k in range(j, len(p), 3):
        cols.extend([k+1, k+2])
    def profile(par):
        x, _ = shape(t, par, det, quadratic)
        return (x[:, j-5:] @ par[j::3])[use]
    sensitivity = []
    for k in cols:
        dp = np.eye(len(p))[k]*{0: 5., 1: 1., 2: 2.e-4, 3: .001, 4: .001}.get(k, 1.)
        # Include the explicit reference-depth term in the linearization.
        if k < 5:
            z = 0.
            if k == 0:
                z = 1.
            h = np.empty_like(d)
            for start in range(0, len(d), 128):
                i = slice(start, start+128)
                delta = curves(t[use], p+dp, u[:, i])-curves(t[use], p-dp, u[:, i])
                h[i] = z+(weights[:, i]*delta*scale[:, None]).sum(0)/(2.*dp[k])
        else:
            h = -(weights.T @ (profile(p+dp)-profile(p-dp)))/(2.*dp[k])
        sensitivity.append(h)
    jac = np.stack(sensitivity, axis=1)
    modes = jac @ np.linalg.cholesky(light["cov"][np.ix_(cols, cols)])
    score = np.zeros((len(t), len(d)))
    score[use] = weights*residual
    sigma = (np.nanstd(residual, axis=0, ddof=b.shape[1]+1)*np.linalg.norm(weights, axis=0))
    if not np.all(np.isfinite(d+sigma)) or np.any(sigma <= 0):
        raise ValueError("Invalid depths")
    return d, sigma, modes, score, use


def blocks(score, cadence, seconds):
    n = int(round(seconds/cadence))
    z = np.add.reduceat(score, np.arange(0, len(score), n), axis=0)
    return z[np.sum(z*z, axis=1) > 0.]


def lags(z, pixel, limit=25):
    out = []
    for lag in range(1, min(limit+1, len(pixel)//2)):
        i = np.where(abs(pixel[lag:]-pixel[:-lag]) == lag)[0]
        out.append(np.sum(z[:, i]*z[:, i+lag])/len(i) if len(i) else 0.)
    return np.array(out)


def covariance(data, light, depth):
    y, sigma, modes, influence, use = depth
    px = data["pixel"]
    step = float(np.median(np.diff(light["seconds"])))
    batch = [blocks(influence/sigma, step, s) for s in (60, 180, 450, 900)]
    # Fit a positive exponential kernel on alternating 180-s score blocks.
    z = batch[1]
    even, odd = z[::2]*np.sqrt(2.), z[1::2]*np.sqrt(2.)
    def summary(x):
        return np.sum(x*x)/x.shape[1], lags(x, px)
    scale, corr = summary(even)
    valid_scale, valid_corr = summary(odd)
    def model(p):
        return p[0]*np.exp(-np.arange(1, len(corr)+1)/p[1])
    fit = least_squares(lambda p: model(p)-corr/scale, [.025, 4.], bounds=([0., 1.], [.8, 30.]))
    amplitude, length = fit.x
    multipliers = [np.sqrt(summary(x)[0]) for x in batch]
    inflation = max(1., *multipliers[:3])
    s = sigma*inflation
    distance = abs(np.subtract.outer(px, px))
    kernel = np.exp(-distance/length)
    c = ((1.-amplitude)*np.eye(len(y))+amplitude*kernel)*np.outer(s, s)
    # Carry additional coherent spectral trends diagnosed in time-block residuals.
    i = (np.arange(len(y))+.5)/len(y)
    f = np.cos(np.pi*np.arange(min(12, len(i)))[:, None]*i)
    f /= np.linalg.norm(f, axis=1, keepdims=True)
    observed = np.sum((z @ f.T)**2, axis=0)
    expected = np.sum((f @ (c/np.outer(sigma, sigma)))*f, axis=1)
    excess = np.where(observed > expected*(1.+3.*np.sqrt(2./len(z))), observed-expected, 0.)
    slow = f.T[:, excess > 0]*sigma[:, None]*np.sqrt(excess[excess > 0])
    u = np.column_stack((modes, slow))
    c += u @ u.T
    val_rms = np.sqrt(valid_scale/scale)
    val_error = np.max(abs(valid_corr/valid_scale-model(fit.x)))
    details = dict(n=int(len(y)), beta=multipliers, corr_fraction=float(amplitude),
                   length=float(length), lag_validation_max=float(val_error),
                   alternate_block_rms_ratio=float(val_rms), slow_modes=slow.shape[1],
                   median_shape_ppm=float(np.median(np.linalg.norm(modes, axis=1))),
                   median_sigma=float(np.median(s)), block_count=len(z),
                   validation=bool(.85 < val_rms < 1.15 and val_error < .08 and
                                   .80 < multipliers[-1]/inflation < 1.25))
    # The per-detector offset prior remains separate from the extraction covariance.
    return c, s, u, details


def derive(data, light, det):
    depth = estimate(data, light, det)
    c, s, u, info = covariance(data, light, depth)
    linear, _ = estimate_white(data, det, quadratic=False)
    alt = estimate(data, linear, det, noise=False)
    if len(light["pars"]) > 9:
        masked = estimate(data, light, det, mask=True, noise=False)
    else:
        masked = depth[0]
    info.update(linear_shift_ppm=float(np.average(alt-depth[0], weights=s**-2)),
                masked_spot_shift_ppm=float(np.average(masked-depth[0], weights=s**-2)))
    result = {k: data[k] for k in ("pixel", "wave", "width")}
    result.update(y=depth[0], sigma=s, covariance=c, linear=alt, masked=masked,
                  modes=u, influence=depth[3], used=depth[4])
    return result, info


def combine(results):
    data = {k: np.concatenate([r[k] for r in results])
            for k in ("pixel", "wave", "width", "y", "sigma", "linear", "masked")}
    data.update(det=np.concatenate([np.full(len(r["y"]), i+1) for i, r in enumerate(results)]),
                covariance=block_diag(*(r["covariance"] for r in results)),
                modes=block_diag(*(r["modes"] for r in results)))
    return data


def main(raw, white, band):
    inputs = read(WORK / raw / "qc.json")
    fits = read(WORK / white / "fits.json")
    details = {}
    result = []
    for detector in inputs:
        def load(job, pin):
            path = WORK / job / f"{detector}.npz"
            if digest(path) != pin:
                raise ValueError("Unverified depth input")
            with np.load(path) as f:
                return dict(f)
        data = load(raw, inputs[detector]["sha256"])
        light = load(white, fits[detector]["sha256"])
        item, info = derive(data, light, detector)
        file = OUT / (detector+".npz")
        np.savez(file, influence=item.pop("influence"), used=item.pop("used"))
        details[detector] = dict(info, influence_sha256=digest(file))
        print(detector, info)
        result.append(item)
    joint = combine(result)
    a, h = operators(joint, {"G": 300, "S": 150, "M": 55}[band])
    dest = OUT / "depth.npz"
    np.savez(dest, **joint)
    save(OUT / "checks.json", dict(detectors=details, sha256=digest(dest),
                                   n=len(joint["y"]), bins=a.shape[0], contrasts=h.shape[0]))


if __name__ == "__main__":
    main(*sys.argv[1:])
