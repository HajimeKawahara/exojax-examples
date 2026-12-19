"""Separate signal and noise along one unfinished nonlinear P8 recovery fit."""

import argparse
import json
from pathlib import Path

import numpy as np

import retry_rce_p8_local_recovery_2026_12_16 as retry
from retry_rce_p8_local_recovery_2026_12_16 import BASE, N, ROOT, fit, pin, read, require, verify


def inspect(request):
    """Use only the measurements in the history of this request."""
    record = read(request)
    trial = record["trajectory"]
    require(trial["status"] == "pending" and trial["noise"] == "supplied" and record["layers"] == N
            and trial["requested"] == record["parameters"], "Expected a pending noisy fit")
    archive = {str(verify(m).relative_to(ROOT)): m["sha256"] for m in record["history"]}
    require(len(archive) == len(record["history"]), "Duplicate input")
    for f in (request, __file__, fit.__file__, retry.__file__):
        key, code = str(Path(f).resolve().relative_to(ROOT)), pin(f)["sha256"]
        require(archive.setdefault(key, code) == code, "Changed recovery code")

    def source(key):
        return verify(dict(path=ROOT/key, sha256=archive[key]))

    with np.load(source(BASE+fit.local.restarted.tag(N)+"_p7.npz")) as z:
        truth, signal, jac, sigma = (z["parameters"][0], z["prediction"][0], z["spectral_jacobian"], z["sigma"])
    anchor = fit.path.trial.anchor(N)
    bounds = tuple(np.array(anchor.config[k]) for k in ("prior_lower", "prior_upper"))
    widths = bounds[1]-bounds[0]
    require(np.array_equal(truth, anchor.p) and np.array_equal(truth, record["reference_parameters"])
            and np.array_equal(sigma, anchor.sigma), "Wrong injected signal")
    bank = {}
    for key in archive:
        if not (key.startswith(BASE+"recovery_") and key.endswith("_verified.json")):
            continue
        tag = key[len(BASE):-len("_verified.json")]
        item = retry.saved(tag)
        require(item["root_checks"]["passed"] and item["root_checks"]["same_local_mask"]
                and all(archive.get(k) == v for k, v in item["archive"].items()), "Changed response history")
        with np.load(source(BASE+tag+"_p7.npz")) as z:
            point = tuple(z["parameters"][0])
            require(np.array_equal(z["sigma"], sigma) and point not in bank, "Wrong measurement")
            fit.check_slopes(z, signal)
            bank[point] = z["prediction"][0], z["spectral_jacobian"]
    require(fit.requests(truth, signal, sigma, bounds, bank) == trial, "Changed path or seed")

    _, noisy = fit.observations(signal, sigma)[1]
    noise = (noisy-signal)/sigma
    rows = []
    for step in trial["history"]:
        x = np.array(step["point"])
        f, j = bank[tuple(x)]
        delta, dp = (f-signal)/sigma, x-truth
        value = float(delta@delta-2.*delta@noise)
        require(abs(step["chi_square"]-noise@noise-value) < 1.e-9, "Wrong likelihood contrast")
        left, right = (jac@dp)/sigma, (j@dp)/sigma
        u, s, v = np.linalg.svd(j*widths/sigma[:, None], full_matrices=False)
        require(s[1] > s[2] > s[0]*1.e-10 and v[-1, 1] != 0., "Unresolved weak direction")
        weak = v[-1]*np.sign(v[-1, 1])
        row = dict(point=x.tolist(), accepted=step["accepted"], signal_cost=float(delta@delta),
                   noise_gain=float(2.*delta@noise), chi_change=value, singular_values=s.tolist(),
                   weak_direction=weak.tolist(), truth_error=float(np.linalg.norm(delta-left)),
                   endpoint_error=float(np.linalg.norm(delta-right)), tangent_chi_change=float(left@(left-2.*noise)))
        if step["accepted"]:
            # Recover the Gauss-Newton step in an independent orthogonal basis.
            rhs = u.T@((noisy-f)/sigma)
            move = v.T@(rhs/s)
            require(np.allclose(move*widths, step["correction"], atol=1.e-10, rtol=1.e-10)
                    and abs(np.linalg.norm(rhs)-step["predicted_norm"]) < 1.e-9, "Inconsistent correction")
            row["weak_fraction"] = float((move@weak)**2/(move@move))
        rows.append(row)
    return dict(schema="exojax.p8-fit-geometry/1", archive=archive, truth=truth.tolist(), seed=trial["seed"],
                truth_chi=float(noise@noise), steps=rows, requested=trial["requested"], status=trial["status"],
                scope="Measured contrasts in one noisy fit. No claim about recovery or posterior probability.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = inspect(args.request)
    if args.output:
        with args.output.open("x") as out:
            print(json.dumps(report, allow_nan=False, sort_keys=True, indent=2), file=out)
    for item in report["steps"]:
        print(item["chi_change"], item["tangent_chi_change"], item.get("weak_fraction"))
