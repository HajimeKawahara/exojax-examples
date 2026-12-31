"""Inject two synthetic visits at the training cadence, keeping every training mask."""
import numpy as np

from contrast import operators, Normal, push
from depth import estimate
from likelihood import measure
from photometry import basis, estimate_white
from system import limb, center
from trial import WORK, OUT, save


def inject(rng, data, det, crossing):
    t = (data["stamp"]-center(data["stamp"]))*86400.
    n = len(data["wave"])
    law = limb(data["wave"])
    dt = rng.uniform(-30., 30.)
    d = 3400.+25.*np.sin(2.*np.pi*data["pixel"]/5.)+60.*np.cos(7.*data["wave"])
    size = 3400.
    loss = basis(t, size, dt, 1., law)
    tangent = (basis(t, size+10., dt, 1., law)-basis(t, size-10., dt, 1., law))*.05
    loss += tangent*(d-size)
    drift = .00025*t/1.e4+.0002*(t/1.e4)**2 + .001*np.exp(-(t-t[0])/600.)
    flux = (1.+drift[:, None])*(1.-loss*1.e-6)
    if crossing:
        flux += .00045*np.exp(-.5*((t[:, None]-300.)/165.)**2)
    noiseless = flux.copy()
    flux += 1.e-6*(rng.normal(size=flux.shape)*data["noise"]+rng.normal(size=(len(t),1))*65.)
    flux[~np.isfinite(data["y"])] = np.nan
    y = (flux/np.nanmedian(flux, axis=0)-1.)*1.e6
    white = np.nansum(y/data["noise"]**2, axis=1)/np.sum(np.isfinite(y)/data["noise"]**2, axis=1)
    replica = dict(data, y=y, white=white)
    fit, info = estimate_white(replica, det)
    measured = estimate(replica, fit, det, noise=False)
    mask = estimate(replica, fit, det, noise=False, mask=True)
    clean = dict(replica, y=(noiseless/np.median(noiseless, axis=0)-1.)*1.e6)
    recovered = estimate(clean, fit, det, noise=False)
    return d, measured, mask, recovered, dict(time_error_s=float(info["time_sec"]-dt),
        injected=bool(crossing), crossing_count=len(info["spots"]), n=len(d))


def main():
    g = measure("G")
    _, h = operators(g)
    _, c = push(h, g["y"], g["covariance"])
    z = Normal(c)
    rng = np.random.default_rng(11041053)
    tests = []
    for crossing in (False, True):
        values = []
        for det in ("nrs1", "nrs2"):
            with np.load(WORK / "rawG11" / (det+".npz")) as f:
                values.append(inject(rng, dict(f), det, crossing))
        d, y, masked, clean = [np.concatenate([v[k] for v in values]) for k in range(4)]
        def metric(x):
            r = z.whiten(h @ (x-d))
            return dict(rms=float(np.sqrt(np.mean(r*r))), maximum=float(np.max(abs(r))),
                        median_ppm=float(np.median(x-d)))
        info = dict(visits=[v[-1] for v in values], observed=metric(y), masked=metric(masked),
                    clean=metric(clean))
        info["pass_check"] = (all((v[-1]["crossing_count"] > 0) == crossing for v in values)
            and abs(info["observed"]["rms"]-1.) < .15 and info["clean"]["rms"] < .05)
        print(info)
        tests.append(info)
    save(OUT / "check.json", tests)


if __name__ == "__main__":
    main()
