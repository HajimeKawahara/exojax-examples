"""Independent detector white curves and linearized column depths in ppm."""
import batman
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.optimize import least_squares

from system import AR, INC, ECC, OMEGA, PERIOD, center, limb


def mad(x):
    return 1.4826022*np.nanmedian(np.abs(x-np.nanmedian(x)))


def transit(t, d, dt, stretch, u1, u2):
    """Flux deficit at time t in seconds relative to the external ephemeris."""
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a = dt/86400., PERIOD, np.sqrt(d/1.e6), AR/stretch
    p.inc, p.ecc, p.w = INC, ECC, OMEGA
    p.limb_dark, p.u = "quadratic", [u1, u2]
    m = batman.TransitModel(p, np.ascontiguousarray(t/86400.))
    return (1.-m.light_curve(p))*1.e6


def basis(t, d, dt, stretch, u):
    # The unnormalized blocked intensity is linear in both limb coefficients.
    z = transit(t, d, dt, stretch, 0., 0.)
    a = (5./6.*transit(t, d, dt, stretch, .5, 0.)-z)*2.
    b = (11./12.*transit(t, d, dt, stretch, 0., .5)-z)*2.
    return (z[:, None]+a[:, None]*u[0]+b[:, None]*u[1])/(1.-u[0]/3.-u[1]/6.)


def baseline(t, detector, quadratic=False):
    x = (t-t.mean())/1.e4
    tau = 2100. if detector == "mirimage" else 600.
    cols = [np.ones(len(t)), x, np.exp(-(t-t[0])/tau)]
    if quadratic:
        cols.append(x*x)
    return np.stack(cols, axis=1)


def estimate_white(data, detector, quadratic=True):
    t = (data["stamp"]-center(data["stamp"]))*86400.
    y = data["white"]
    step = np.median(np.diff(t))
    good = (t-t[0] > (1500. if detector == "mirimage" else 600.)) & np.isfinite(y)
    scatter = mad(np.diff(y[good]))/np.sqrt(2.)
    if not np.isfinite(scatter) or scatter <= 0:
        raise ValueError("Unusable white light")
    good &= abs(y-median_filter(np.nan_to_num(y), size=15)) < 6.*scatter
    base = baseline(t, detector, quadratic)
    j = 5+base.shape[1]
    u = limb(data["wave"])
    v = np.average(u, axis=1, weights=data["noise"]**-2)

    def model(p):
        d, dt, stretch, du, dv = p[:5]
        signal = transit(t, d, dt, stretch, v[0]+du, v[1]+dv)
        result = base @ p[5:j] - signal
        for amp, loc, width in p[j:].reshape(-1, 3):
            result += amp*np.exp(-.5*((t-loc)/width)**2)
        return result, signal

    def resid(p):
        r = (model(p)[0]-y)[good]/scatter
        return np.r_[r, p[1]/150., (p[2]-1.)/.015, p[3]/.055, p[4]/.045]

    p = np.array([3360., 0., 1., 0., 0., 100., 0., 0.])
    low = [1900., -600., .94, -.12, -.075, -1.e4, -1.e4, -1.e4]
    high = [5500., 600., 1.06, .12, .075, 1.e4, 1.e4, 1.e4]
    if quadratic:
        p = np.r_[p, 0.]
        low.append(-1.e4)
        high.append(1.e4)
    peaks = []
    for attempt in range(3):
        fit = least_squares(resid, p, bounds=(low, high), x_scale="jac", loss="soft_l1",
                            f_scale=2.5, max_nfev=150)
        if not fit.success:
            raise ValueError("White fit failed")
        p = fit.x
        smooth = gaussian_filter1d(np.where(good, y-model(p)[0], 0.), 120./step)
        out = good & (model(p)[1] == 0)
        mask = good & (model(p)[1] > .93*p[0])
        for _, loc, width in p[j:].reshape(-1, 3):
            mask &= abs(t-loc) > 3.*width
        err = max(mad(smooth[out]), scatter/np.sqrt(2*np.sqrt(np.pi)*120./step))
        peaks.append(float(np.max(smooth[mask], initial=0.)/err))
        if attempt == 2 or peaks[-1] < 5.:
            break
        loc = t[np.argmax(np.where(mask, smooth, -np.inf))]
        low.extend([0., loc-240., 60.])
        high.extend([1500., loc+240., 600.])
        p = np.r_[p, min(1400., peaks[-1]*err), loc, 180.]

    pred, loss = model(p)
    r = y-pred
    # Median over nonoverlapping time blocks to guard against red noise.
    inflation = [1.]
    for length in [60, 300, 900]:
        n = round(length/step)
        b = len(t)//n
        blocks = np.where(good[:b*n], r[:b*n], np.nan).reshape(b, n)
        valid = np.all(np.isfinite(blocks), axis=1)
        if valid.sum() >= 5:
            inflation.append(float(np.std(blocks[valid].mean(1), ddof=1)*np.sqrt(n)/scatter))
    cov = np.linalg.inv(fit.jac.T @ fit.jac)*max(inflation)**2
    duration = (np.ptp(t[loss > 0])+step)/3600.
    pre, post = (int(np.sum(good & (loss == 0) & (sgn*(t-p[1]) > 0))) for sgn in (-1., 1.))
    if min(pre, post)*step < 180. or np.max(abs(p[1:2])) > 595.:
        raise ValueError("Insufficient out-of-transit baseline or unstable timing")
    info = dict(d_ppm=float(p[0]), time_sec=float(p[1]), duration_h=duration,
                stretch=float(p[2]), u=(v+p[3:5]).tolist(), adjustment=p[3:5].tolist(),
                error=np.sqrt(cov.diagonal()).tolist(), white_ppm=float(scatter),
                beta=inflation, peaks=peaks, spots=p[j:].reshape(-1, 3).tolist(),
                good=int(good.sum()), pre_min=pre*step/60., post_min=post*step/60.,
                coefficients=p[5:j].tolist(), residual_rms=float(np.std(r[good])))
    light = dict(seconds=t, good=good, white=y, model=pred, loss=loss, cov=cov, pars=p,
                 quadratic=quadratic)
    return light, info
