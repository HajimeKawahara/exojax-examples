"""Freeze the independent extractions, validation design and numerical prerequisites."""
from pathlib import Path
import platform
from importlib.metadata import version
import sys
import numpy as np
from scipy.stats import multivariate_normal

from contrast import operators, push, Normal
from intake import VISITS
from likelihood import measure, marginal, transform, OFFSET
from response import DEPTH
from trial import WORK, OUT, digest, read, save


def register():
    visits = read("mceg/evidence/visits11.json")
    checks = {}
    for role in ("G1", "S", "M"):
        b = role[0]
        job = DEPTH[b]
        inputs, raw, white = "input"+role+"a", "raw"+role+"1", "white"+role+("2" if b == "G" else "1")
        files = [inputs+"/files.json", inputs+"/event", raw+"/qc.json", white+"/fits.json",
                 job+"/depth.npz", job+"/checks.json", "opt"+b+"1/response.json",
                 "opt"+b+"1/optics.npz"]
        for detector in VISITS[role][2]:
            files.extend(f"{name}/{detector}.npz" for name in [raw, white, job])
        data = measure(b)
        a, h = operators(data, {"G":300, "S":150, "M":55}[b])
        c = data["covariance"]
        avg, cov = push(a, data["y"], c)
        # An independent evaluation of both log-determinant and quadratic terms.
        rng = np.random.default_rng(11052)
        v = rng.normal(size=(3, a.shape[1]))*np.array([[200.], [13.], [8.]])
        v[0] += data["y"]-3400.
        # Use one common offset for this algebra check only.
        z = (a @ v.T).T
        base = cov+OFFSET**2
        ref = multivariate_normal.logpdf(z[0], cov=base+z[1:].T @ z[1:])
        ref -= multivariate_normal.logpdf(np.zeros(len(avg)), cov=base)
        err = float(abs(marginal(v @ transform(a, c).T, np)-ref))
        if err > 1.e-6:
            raise ArithmeticError("Calibration mismatch")
        diag = []
        for det in np.unique(data["det"]):
            i = np.flatnonzero((data["det"][:-1] == det) & (data["det"][1:] == det) &
                               (abs(np.diff(data["pixel"])) == 1))
            r = np.diff(data["y"])[i]/np.sqrt(c[i,i]+c[i+1,i+1]-2.*c[i,i+1])
            diag.append(dict(n=len(r), rms=float(np.sqrt(np.mean(r**2))), max_z=float(abs(r).max())))
        check = read(WORK / job / "checks.json")["detectors"]
        valid = all(q["validation"] for q in check.values()) and all(.9 < q["rms"] < 1.1 for q in diag)
        record = dict(catalog=visits["visits"][role], role=role, extraction=job, units="ppm",
                      status="training" if role != "M" else "exploratory",
                      files={path:digest(WORK / path) for path in files},
                      checks=check, adjacent=diag, n=len(c), means=len(avg), contrasts=h.shape[0],
                      pass_internal_check=valid, log_density_error=err)
        save(OUT / (role+".json"), record)
        checks[role] = digest(OUT / (role+".json"))
        print(role, valid, diag, err)
        if b == "G":
            keep = ("wave", "width", "det", "pixel", "sigma", "covariance")
            np.savez(OUT / "nominal.npz", **{k: data[k] for k in keep})
            # Only training-derived arrays, no observed validation flux or file digest.
            save(OUT / "G2.json", dict(role="G2", reserved=True, catalog=visits["visits"]["G2"],
                 nominal_sha256=digest(OUT / "nominal.npz"), based_on=checks[role],
                 means=a.shape[0], contrasts=h.shape[0], rule="Fixed nominal G1 support and design errors"))
            checks["G2"] = digest(OUT / "G2.json")
    modules = ("mceg", "jax", "jaxlib", "numpy", "scipy", "astropy", "batman-package",
               "matplotlib", "nautilus-sampler", "h5py", "scikit-learn", "hitran-api")
    save(OUT / "design.json", dict(visits=checks, design=digest("hatp11b/design.md"),
         protocol=digest("hatp11b/protocol.md"), prior=digest(WORK/"pre2022.json"),
         versions={k: version(k) for k in modules}, python=sys.version, machine=platform.machine(),
         settings=dict(calibration=11041051, verification=11041052, diagnostics=11041053, count=1024,
                       diagnostic_count=256, min_signal=5, min_ess=500, peak=.05, max_error=.5),
         access="G2 closed"))


if __name__ == "__main__":
    register()
