"""Refit the common eclipse time after deleting simultaneous time blocks.

Keep the archived geometry, weights, pixel selection and spectral clipping.
The timing search uses all retained white integrations before clipping.
"""

import argparse
from functools import lru_cache
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path

import numpy as np

import analyze_rce_p8_observation_2026_12_15 as baseline
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify

PRIOR = ROOT/"mceg/studies/wasp18b/observation.json"
# Each length divides the consecutive 2652 integrations exactly.
LENGTHS = (6, 12, 26, 39, 78)


def inputs():
    report = read(PRIOR)
    for path, digest in report["archive"].items():
        verify(dict(path=ROOT/path, sha256=digest))
    candidate = Path(read(ROOT/"results/rce_wasp18b_final8_prior_plan.json")["observation"])
    obs = baseline.load_emission_candidate(candidate)
    script = verify(report["controls"]["reduction"])
    require(obs.sha256 == report["external"] and pin(script)["sha256"] ==
            obs.summary["provenance"]["script"]["sha256"], "Changed reduction")
    spec = spec_from_file_location("eclipse", script)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    with np.load(candidate.with_name("diagnostics.npz"), allow_pickle=False) as z:
        data = {key: z[key] for key in z.files}
    return obs, mod, data


def experiment(obs, fit, d, lengths, progress):
    recipe = obs.recipe
    center = obs.summary["eclipse_center_bmjd_tdb"]
    index, time, keep = (d[k] for k in ("integration", "time_bmjd_tdb", "keep"))
    white, white_err = (d[k] for k in ("white_observed", "white_error"))
    active = np.flatnonzero(keep)
    require(len(active) == 2652 and np.all(np.diff(index[active]) == 1), "Unexpected gaps")
    used, y, error = (d[k][obs.row_indices] for k in ("mask", "observed", "error"))
    require(not used[:, ~keep].any() and used.shape == (121, len(index)), "Different spectra")

    @lru_cache(maxsize=256)
    def design(c):
        return fit.design_matrix(time, index, c, recipe)

    def depths(mask, c):
        x, _, v = design(c)
        out = []
        for m, values, e in zip(used, y, error, strict=True):
            use = m & mask
            require(use.sum() >= recipe["minimum_fit_samples"] and fit._coverage(time, v, use, c),
                    "Inadequate coverage after a deletion")
            b, _, rank, singular = np.linalg.lstsq(x[use]/e[use, None], values[use]/e[use], rcond=None)
            require(rank == x.shape[1] and singular[0] < 1.e9*singular[-1] and b[0] > 0.,
                    "Ill-conditioned partial fit")
            out.append(b[2]/b[0])
        return np.array(out)

    replay = fit.fit_center(time, index, white, white_err, keep, recipe)
    require(replay == center, "Could not reproduce the timing search")
    full = depths(keep, center)
    np.testing.assert_allclose(full, obs.fp_fs, atol=1.e-12, rtol=0.)
    rows = []
    for length in lengths:
        require(len(active) % length == 0, "Unequal groups")
        blocks = active.reshape(-1, length)
        fixed, refitted, shifts = [], [], []
        for k, block in enumerate(blocks):
            mask = keep.copy()
            mask[block] = False
            c = fit.fit_center(time, index, white, white_err, mask, recipe)
            a = depths(mask, center)
            b = a if c == center else depths(mask, c)
            if k in (0, len(blocks)//2, len(blocks)-1):
                for j in [0, 60, 120]:
                    test = fit.fit_curve(time, index, y[j], error[j], used[j] & mask, c, recipe, clip=False)
                    np.testing.assert_allclose(test["fp_fs"], b[j], atol=1.e-12, rtol=0.)
            shifts.append((c-center)*86400.)
            fixed.append(a)
            refitted.append(b)
            if k % 100 == 0:
                progress(length, k+1, len(blocks))
        rows.append(dict(length=length, starts=index[blocks[:, 0]].tolist(), timing_seconds=shifts,
                         fixed=np.asarray(fixed).tolist(), refitted=np.asarray(refitted).tolist()))
        progress(length, len(blocks), len(blocks))
    return dict(rows=rows, center=replay, spectral_replay=float(max(abs(full-obs.fp_fs))),
                spectrum=full.tolist(), sigma=obs.uncertainty.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.touch(exist_ok=False)
    obs, fit, data = inputs()
    result = experiment(obs, fit, data, LENGTHS, lambda *a: print(*a, flush=True))
    result.update(schema="exojax.delete-block/1", external=obs.sha256,
                  inputs=list(map(pin, [__file__, PRIOR, baseline.__file__])))
    args.output.write_text(json.dumps(result, allow_nan=False))
