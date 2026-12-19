"""Stress the conditional observations with simultaneous TESS geometry changes.

Use the marginal TESS scales in Coulombe et al. (2023), Extended Data Table 1.
The 27 combinations have no probabilities. Neither the eclipse likelihood
nor the prior is changed. Each fit uses all retained integrations and the
archived spectral masks. The atmosphere has fixed incident flux throughout.
"""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from _rce_broadband import irradiation_flux
import analyze_rce_p8_detector_2026_12_15 as controls
from measure_rce_p8_timing_2026_12_15 import ROOT, inputs, pin, read, require, verify

STUDY = ROOT/"mceg/studies/wasp18b"
CENTER = "results/rce_p7_candidate_2026_12_15_replayed.jsonl"
TESS = {"radius_ratio": (.09783, .00028), "a_over_rstar": (3.496, .029),
        "impact": (.360, .026)}
TABLE = "https://pure-oai.bham.ac.uk/ws/portalfiles/portal/223958345/s41586-023-06230-1.pdf#page=28"


def center(obs):
    """Read exactly the repeated local solution and recheck its response."""
    files = [STUDY/"candidate.json", STUDY/"detector.json"]
    start, detector = map(read, files)
    archive = {}
    for record in (start, detector):
        for key, digest in record["archive"].items():
            require(archive.setdefault(key, digest) == digest, "Conflicting input")
            verify(dict(path=ROOT/key, sha256=digest))
    for item in (*files, __file__, ROOT/"examples/_rce_broadband.py", ROOT/"examples/_rce_wasp18b.py"):
        key = str(Path(item).resolve().relative_to(ROOT))
        require(archive.setdefault(key, pin(item)["sha256"]) == pin(item)["sha256"], "Changed source")
    rows = list(map(json.loads, (ROOT/CENTER).read_text().splitlines()))
    pairs = [(f, j) for row in rows if row["event"] in ("resolved", "repeat_spectra")
             for p, f, j in zip(row["points"], row["prediction"], row["response"], strict=True)
             if p == start["candidate"]]
    require(CENTER in archive and start["proposed_start_checked"] and len(pairs) == 2 and pairs[0] == pairs[1]
            and detector["external"] == obs.sha256, "Missing candidate spectrum")
    f, j = map(np.asarray, pairs[0])
    np.testing.assert_allclose(np.linalg.svd(j/obs.uncertainty[:, None], compute_uv=False),
                               start["singular_values"], rtol=1.e-10)
    np.testing.assert_allclose(np.sum(((f-obs.fp_fs)/obs.uncertainty)**2), start["chi_square"][-1], rtol=1.e-10)
    return np.asarray(start["candidate"]), f, j, archive


def stress(recipe, signs):
    if not signs:
        return recipe.copy()
    radius, distance, impact = [m+s*d for (m, d), s in zip(TESS.values(), signs, strict=True)]
    inclination = np.degrees(np.arccos(impact/distance))
    np.testing.assert_allclose(distance*np.cos(np.radians(inclination)), impact, atol=1.e-14, rtol=0.)
    return dict(recipe, radius_ratio=radius, a_over_rstar=distance, inclination_deg=inclination)


def projection(obs, local, rec, fitted):
    """Compare the linearized fits at equal irradiation and account for area."""
    p, f, jac = local
    sigma, depths, recipe = obs.uncertainty, obs.fp_fs, obs.recipe
    a, a0 = rec["a_over_rstar"], recipe["a_over_rstar"]
    area = (rec["radius_ratio"]/recipe["radius_ratio"])**2
    offset = np.array([0., 0., 2.*np.log(a/a0)])
    require(np.log(.1) < p[2]+offset[2] < 0., "Mapped irradiation outside the original prior")
    np.testing.assert_allclose(irradiation_flux(1., a, np.exp(p[2]+offset[2])),
                               irradiation_flux(1., a0, np.exp(p[2])), rtol=3.e-15, atol=0.)
    w = jac/sigma[:, None]
    inv = np.linalg.pinv(w)
    std = np.linalg.norm(inv, axis=1)
    change = (fitted/area-depths)/sigma
    projected = inv@change+offset
    before = np.linalg.lstsq(w, (depths-f)/sigma, rcond=None)[0]
    after = np.linalg.lstsq(area*w, (fitted-area*f)/sigma, rcond=None)[0]
    np.testing.assert_allclose(projected, after+offset-before, atol=2.e-13, rtol=1.e-10)
    return dict(area=area, log_amplitude_change=float(offset[2]),
                max_bin_sigma=float(max(abs(change))), norm_sigma=float(np.linalg.norm(change)),
                local_sd=std.tolist(), standardized=(projected/std).tolist(),
                linear_estimate=(p+offset+after).tolist(),
                log_likelihood_shift=float(.5*np.sum(((depths-f)/sigma)**2-((fitted-area*f)/sigma)**2)))


def measure(output):
    obs, fit, data = inputs()
    p, f, jac, archive = center(obs)
    t, ids = data["time_bmjd_tdb"], data["integration"]
    blank = np.empty((len(t), 0))
    rows, curves = [], []
    for signs in [(), *product((-1, 0, 1), repeat=3)]:
        rec = stress(obs.recipe, signs)
        fitted, info, _ = controls.design(fit, data, obs, blank, rec)
        if not signs:
            require(info["shift_s"] == 0., "Different center")
            np.testing.assert_allclose(fitted, obs.fp_fs, atol=1.e-12, rtol=0.)
        for i in (0, 60, 120):
            k = obs.row_indices[i]
            x = fit.fit_curve(t, ids, data["observed"][k], data["error"][k], data["mask"][k],
                              info["center"], rec, clip=False)
            np.testing.assert_allclose(x["fp_fs"], fitted[i], atol=1.e-12, rtol=0.)
        result = projection(obs, (p, f, jac), rec, fitted)
        curves.append(fitted)
        rows.append(dict(info, signs=list(signs), inclination_deg=rec["inclination_deg"], **result))
        print(signs, info["shift_s"], np.round(result["standardized"], 3), flush=True)
    path = output.with_suffix(".npz")
    with path.open("xb") as stream:
        np.savez(stream, centers=[v["center"] for v in rows], depth=curves)
    for key, digest in archive.items():
        verify(dict(path=ROOT/key, sha256=digest))
    archive[str(path.resolve().relative_to(ROOT))] = pin(path)["sha256"]
    result = dict(schema="exojax.p7-geometry/1", parameters=p.tolist(), external=obs.sha256,
                  archive=archive, table=TABLE, table_column="TESS", axes=list(TESS), scales=TESS,
                  rows=rows, spectra=str(path.resolve().relative_to(ROOT)), fixed_masks=True,
                  independent_marginals_assumed=False, atmospheric_refit=False, target_changed=False)
    with output.open("x") as out:
        print(json.dumps(result, indent=2, allow_nan=False), file=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    measure(parser.parse_args().output)
