"""Test trace morphology and geometry with the candidate eclipse reduction.

Coulombe et al. (2023), Methods and Extended Data Table 1 supply the
detector motivation and marginal perturbation sizes. Keep the local time
stamps. Use the published light curves only to verify the integration order.
No archive timestamps, flux corrections or prior probabilities are adopted.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import prepare_rce_p8_detector_2026_12_15 as source
import analyze_rce_p8_time_windows_2026_12_15 as windows
from measure_rce_p8_timing_2026_12_15 import ROOT, pin, read, require, verify

RAW = ROOT/"results/rce_p8_detector_2026_12_15.npz"
WINDOWS = ROOT/"mceg/studies/wasp18b/windows.json"
PAPER = "https://www.nature.com/articles/s41586-023-06230-1.pdf#page=27"
SIGMA = dict(radius_ratio=.00028, period_days=.000000069, a_over_rstar=.021, inclination_deg=.30,
             stellar_beaming_ppm=5.2, stellar_ellipsoidal_ppm=5.6)
CENTER_SIGMA = .000092
LAGS = np.arange(-2, 3)


def alignment(data, archive, step):
    """The public figure has one fewer time sample than the detector series."""
    ids = data["integration"]
    pc = archive["components"]
    require(archive["source"].item() == source.SOURCE and np.array_equal(ids, np.arange(1,2721))
            and pc.shape == (2720, 3) and archive["flux"].shape == (2719,), "Changed exposure series")
    local = np.diff(data["white_observed"])
    public = np.diff(archive["flux"])
    baseline = np.c_[np.ones(len(ids)), ids, ids >= step, pc[:, 1:]]
    tests = []
    for block in np.array_split(np.arange(70, 2713), 6):
        correlations, errors = [], []
        sys = archive["systematics"][block]
        for lag in LAGS:
            correlations.append(np.corrcoef(local[block], public[block+lag])[0, 1])
            x = baseline[block-lag]
            b = np.linalg.lstsq(x, sys, rcond=None)[0]
            errors.append(np.std(sys-x@b)*1.e6)
        require(LAGS[np.argmax(correlations)] == LAGS[np.argmin(errors)] == -1,
                "Ambiguous mapping from public figure to raw integrations")
        tests.append(dict(flux_correlations=correlations, systematic_rms_ppm=errors))
    offset = ((data["time_bmjd_tdb"][1:]+2400000.5)-archive["time"])*86400.
    return dict(lags=LAGS.tolist(), tests=tests, public_row_minus_detector_row=-1,
                timestamp_difference_s=[float(min(offset)), float(max(offset))],
                largest_first_component_jump=int(2+np.argmax(abs(np.diff(pc[:,0])))))


def projected(delta, sigma, matrices, distance=0.):
    """Express a depth perturbation in nominal local standard errors."""
    projections = {}
    for key, w in matrices.items():
        inverse = np.linalg.pinv(w)
        scale = np.linalg.norm(inverse, axis=1)
        dt = inverse@(delta/sigma)
        # At fixed incident flux, the original amplitude scales as (a/R*)^2.
        dt[-1] += distance
        projections[key] = (dt/scale).tolist()
    return projections


def held_out(x, flux, error, use, block=78):
    """Exact held-out squared residuals with all other group weights fixed."""
    xw, yw = x[use]/error[use,None], flux[use]/error[use]
    q, r = np.linalg.qr(xw, mode="reduced")
    b = np.linalg.solve(r, q.T@yw)
    residual = yw-xw@b
    n = x.shape[1]
    groups = np.flatnonzero(use)//block
    terms = np.zeros((len(use)//block, n, n+1))
    np.add.at(terms, groups, q[:, :, None]*np.column_stack((q,residual))[:, None,:])
    change = np.linalg.solve(np.eye(n)[None]-terms[:, :, :-1], terms[:, :, -1:])[:, :, 0]
    predicted_error = residual+np.sum(q*change[groups], axis=1)
    # Explicitly refit with group 15 held out. It contains integrations 1239 to 1316.
    train = groups != 15
    direct = np.linalg.lstsq(xw[train], yw[train], rcond=None)[0]
    np.testing.assert_allclose(predicted_error[~train], yw[~train]-xw[~train]@direct,
                               atol=1.e-8, rtol=1.e-9)
    return np.bincount(groups, weights=predicted_error**2, minlength=len(terms))


def design(fit, d, obs, pc, recipe, *, shift=0., diagnostics=False):
    time, index, keep = (d[k] for k in ("time_bmjd_tdb", "integration", "keep"))
    base = fit.design_matrix

    def augmented(*args):
        x, labels, v = base(*args)
        return np.c_[x,pc], labels+["component_2", "component_3"][:pc.shape[1]], v

    white = (time, index, d["white_observed"], d["white_error"], keep)
    with patch.object(fit, "design_matrix", augmented):
        center = fit.fit_center(*white, recipe)+shift
        summary = fit.fit_curve(*white, center, recipe)
        x, _, _ = fit.design_matrix(time, index, center, recipe)
    require(fit.design_matrix is base and summary["accepted"], "Invalid timing fit")
    result = dict(center=center, shift_s=(center-obs.summary["eclipse_center_bmjd_tdb"])*86400.,
                  depth_ppm=summary["fp_fs"]*1.e6, error_ppm=summary["uncertainty"]*1.e6,
                  beta=summary["red_noise_beta"], chi2_per_dof=summary["reduced_chi_squared"])
    x = x[keep]
    fluxes, out, windows_ = [], [], []
    for k in obs.row_indices:
        y, err, use = (d[key][k, keep] for key in ("observed", "error", "mask"))
        b, _, rank, s = np.linalg.lstsq(x[use]/err[use, None], y[use]/err[use], rcond=None)
        require(rank == x.shape[1] and s[0] < 1.e9*s[-1] and b[0] > 0., "Singular light curve")
        fluxes.append(b[2]/b[0])
        if diagnostics:
            out.append(held_out(x, y, err, use))
            windows_.append(next(windows.changes(x, y, err, use, [78]))[0])
    if diagnostics:
        values = np.asarray(out)
        result.update(held_out_by_group=values.sum(axis=0).tolist(), held_out_by_bin=values.sum(axis=1).tolist())
    return np.array(fluxes), result, np.asarray(windows_).T


def evaluate():
    obs, fit, d = windows.analysis.test.inputs()
    audit = read(WINDOWS)
    archive = dict(audit["archive"])
    for p in [__file__, WINDOWS, source.__file__, RAW, ROOT/"examples/_rce_broadband.py"]:
        archive[str(Path(p).resolve().relative_to(ROOT))] = pin(p)["sha256"]
    for file, sha in archive.items():
        verify(dict(path=ROOT/file, sha256=sha))
    require(archive[str(RAW.relative_to(ROOT))] == "2abde0f2f2057c84d6eed4a1d2d3cbb36fafbf51541bc29f7cad8551b98d3654"
            and audit["external"] == obs.sha256, "Unverified light curves")
    recipe, sigma = obs.recipe, obs.uncertainty
    with np.load(RAW) as data:
        ordered = alignment(d, data, recipe["tilt_step_integration"])
        pc = data["components"][:,1:]
    pc = (pc-pc[d["keep"]].mean(axis=0))/pc[d["keep"]].std(axis=0)
    plain = pc[:,:0]
    responses = {}
    for a,name in [("a", "a450"), ("b", "b482")]:
        key = f"results/rce_p8_corrected_checks_2026-12-06_{a}_spectrum.npz"
        with np.load(verify(dict(path=ROOT/key, sha256=archive[key]))) as z:
            responses[name] = z["spectral_jacobian"]/sigma[:,None]
    rows = {}
    for key, regressors, step in [
        ("original", plain, recipe["tilt_step_integration"]), ("morphology", pc, recipe["tilt_step_integration"]),
        ("shifted", plain, ordered["largest_first_component_jump"]),
        ("combined", pc, ordered["largest_first_component_jump"])]:
        f, row, trials = design(fit, d, obs, regressors, dict(recipe, tilt_step_integration=step), diagnostics=True)
        if key == "original":
            require(row["shift_s"] == 0., "Original eclipse center changed")
            np.testing.assert_allclose(f, obs.fp_fs, rtol=0., atol=1.e-12)
        shift = (trials-f)/sigma
        held = np.asarray(row["held_out_by_group"])
        base = rows.get("original", row)
        row.update(tilt_step=step, bin_changes_sigma=((f-obs.fp_fs)/sigma).tolist(),
                   held_out_rms_ratio=float(np.sqrt(held.sum()/sum(base["held_out_by_group"]))),
                   improved_bins=int(np.sum(np.asarray(row["held_out_by_bin"]) < base["held_out_by_bin"])),
                   projected=projected(f-obs.fp_fs, sigma, responses), deletion={})
        for a, w in responses.items():
            u = windows.analysis.geometry(w, np.ones(len(w)))
            q = shift@u.T
            largest = int(abs(q[:,2]).argmax())
            row["deletion"][a] = dict(start=int(d["integration"][d["keep"]][largest]),
                log_irradiation_shift=float(q[largest,2]),
                aligned_sd=np.linalg.norm(windows.analysis.jackknife(q[::78]), axis=0).tolist())
        rows[key] = row
        print(key, row["shift_s"], row["held_out_rms_ratio"], row["projected"]["a450"], flush=True)
    geometry = {}
    for field, step in dict(SIGMA, center=CENTER_SIGMA).items():
        sides = []
        for sign in (-1, 1):
            rec = dict(recipe)
            if field != "center":
                rec[field] += sign*step
            f, row, _ = design(fit, d, obs, plain, rec, shift=sign*step if field == "center" else 0.)
            delta = f*(recipe["radius_ratio"]/rec["radius_ratio"])**2-obs.fp_fs
            distance = 2.*np.log(rec["a_over_rstar"]/recipe["a_over_rstar"])
            sides.append(dict(sign=sign, shift_s=row["shift_s"], largest_data_change_sigma=float(
                max(abs(f-obs.fp_fs)/sigma)), projected=projected(delta, sigma, responses, distance)))
        geometry[field] = dict(step=step, changes=sides)
        print(field, flush=True)
    return dict(schema="exojax.detector/1", archive=archive, external=obs.sha256,
                model_sha256=audit["model_sha256"], parameter_order=audit["parameter_order"],
                source=source.SOURCE, member_checks=source.MEMBERS, license="CC BY 4.0", paper=PAPER,
                alignment=ordered, conditional_tests=rows, geometry=geometry,
                scope="One-at-a-time perturbations. Fixed spectral masks. Local unconstrained projections.",
                limits="Detector predictors come from the same visit. Timing uses the whole white curve.",
                covariance_adopted=False, changed_observation=False, atmospheric_refit=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate()
    if args.output:
        with args.output.open("x") as f:
            print(json.dumps(result, indent=2, allow_nan=False), file=f)
