"""Compare observation-table increments after replaying all resolved arrays."""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_rce_p8_instrument_2026_12_15 as instrument
import measure_rce_p8_line_tables_2026_12_15 as run
from measure_rce_p8_line_tables_2026_12_15 import ROOT, pin, read, require, verify


def compare(left, right, reference):
    """Signed change from the coarser grid to the finer grid, with native scales."""
    y, sigma = reference["observed"], reference["sigma"]
    j0 = reference["spectral_jacobian"]/sigma[:, None]
    inverse = np.linalg.pinv(j0)
    scale = np.linalg.norm(inverse, axis=1)
    f, g = left[0], right[0]
    j, k = left[1:].T/sigma[:, None], right[1:].T/sigma[:, None]
    u, v = (y-f)/sigma, (y-g)/sigma
    delta = (g-f)/sigma
    statistic = float((u-.5*delta)@delta)
    np.testing.assert_allclose(statistic, .5*(u@u-v@v), atol=1.e-9)
    return dict(instrument.compare_spectra(f, g, sigma),
        log_likelihood_change=statistic, log_likelihood_gradient_change=(k.T@v-j.T@u).tolist(),
        relative_jacobian=(np.linalg.norm(k-j, axis=0)/np.linalg.norm(j0, axis=0)).tolist(),
        local_shift_sigma=(inverse@delta/scale).tolist())


def review(path, operator, obs, archive):
    final = read(path)
    name = final["branch"]
    a, ref, files = run.inputs(name)
    require(final["status"] == "complete" and final["samples"] == 681951
            and final["model_sha256"] == a.saved["model_fingerprint"]["sha256"]
            and np.array_equal(ref["sigma"], obs.uncertainty) and np.array_equal(ref["observed"], obs.fp_fs),
            "Missing reference")

    def capture(source):
        f = verify(source)
        key = str(f.relative_to(ROOT))
        require(archive.setdefault(key, source["sha256"]) == source["sha256"], "Conflicting source")
        return f

    for f in files:
        capture(f)
    parents = []
    i, control, spectra = 0, [], []
    seams = []
    start = 0
    for item in [*final["parents"], pin(path)]:
        part = read(capture(item))
        n = len(part["chunks"])
        require(part["parents"] == parents and part["branch"] == name and part["verified_segment"]
                and part["from"] == i and part["manifest"] == final["manifest"] and part["inputs"] == files
                and part["knots"] == final["knots"] and part["order"] == list(run.CONFIGS)
                and part["observation_sha256"] == obs.sha256 and len(part["near"]) == n
                and all(part[k]["restored"] for k in ("coefficient_compatibility", "diffgrid_compatibility",
                         "execution_adapter", "merged_continuation_execution"))
                and part["coefficient_compatibility"]["reads"] == n*8, "Unverified segment")
        control.append(part["coefficient_control"])
        for chunk in part["chunks"]:
            with np.load(capture(chunk)) as data:
                nu, f = data["nu"], data["flux"]
                require(data["index"] == i and np.array_equal(nu, operator["nu"][start:start+len(nu)])
                        and f.shape == (len(run.CONFIGS), 4, len(nu)) and np.isfinite(f).all(),
                        "Unexpected spectral window")
                if i:
                    err = abs(f[:, :, 0]-spectra[-1][:, :, -1])
                    seams.append(float(np.max(err/np.maximum(1., abs(f[:, :, 0])))))
                spectra.append(f[:, :, int(i != 0):])
                start += len(nu)-1
                i += 1
        parents.append(item)
    require(i == 84 and start+1 == 681951 and np.max(control) < 1.e-8, "Incomplete observation inputs")
    spectra = np.concatenate(spectra, axis=-1)
    result = {}
    for key, f, expected in zip(run.CONFIGS, spectra, final["data"], strict=True):
        values, gradient = instrument.saved.replay(dict(operator, spectra=f[:1], tangents=f[1:]), 700.)
        recomputed = np.vstack((values, gradient.T))
        np.testing.assert_allclose(recomputed, expected, rtol=1.e-10, atol=1.e-15)
        result[key] = recomputed
    baseline = np.vstack((ref["prediction"][0], ref["spectral_jacobian"].T))
    native = compare(result["native"], baseline, ref)
    require(native["max_sigma"] < 1.e-6 and max(native["relative_jacobian"]) < 1.e-4,
            "Observation operator or reference changed")
    checks = {}
    for axis in ("temperature", "pressure"):
        first = compare(result[axis+"4"], result[axis+"2"], ref)
        second = compare(result[axis+"2"], result["native"], ref)
        checks[axis] = dict(coarse=first, fine=second, spectrum_contracts=second["norm"] < first["norm"],
                           gradient_contracts=[b < a for a,b in zip(first["relative_jacobian"],
                                                                    second["relative_jacobian"], strict=True)])
    return name, dict(layers=len(a.t)-1, knots=final["knots"], native=native, controls=control,
                      checks=checks, segments=len(parents), chunks=i, samples=start+1,
                      maximum_scaled_seam_difference=max(seams), model_sha256=final["model_sha256"])


def analyze(paths):
    op, obs, control = instrument.anchor()
    archive = {}
    for f in [__file__, instrument.__file__, instrument.saved.__file__, instrument.PLAN, instrument.MANIFEST,
              instrument.REFERENCE, instrument.SPECTRUM]:
        archive[str(Path(f).resolve().relative_to(ROOT))] = pin(f)["sha256"]
    rows = dict(review(p, op, obs, archive) for p in paths)
    require(len(rows) == len(paths) and len({r["model_sha256"] for r in rows.values()}) == 1,
            "Mixed model or duplicate branch")
    return dict(schema="exojax.line-table-increments/1", archive=archive, operator=control, branches=rows,
        parameter_order=["log10_metallicity", "carbon_to_oxygen", "log_irradiation"],
        scope="Resolved observation line opacity only. Both thermal responses use the corrected broadband model.",
        limits="Subsets of one archived grid. No extrapolation in resolution or parameters.",
        global_convergence=False, observation_fit=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.paths)
    if args.output:
        require(set(result["branches"]) == {"a", "b"}, "Missing branch")
        with args.output.open("x") as stream:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=stream)
    for key, row in result["branches"].items():
        print(key, row["native"], row["checks"])
