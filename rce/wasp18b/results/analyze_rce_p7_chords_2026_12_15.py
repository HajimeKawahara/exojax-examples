"""Compare two chord matrices at the same independently verified P7 solutions."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import eigvals

import analyze_rce_p7_refresh_2026_12_15 as reference
import check_rce_p7_current_2026_12_15 as current
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


def compare(seed, row):
    n = len(seed[0])
    count = current.replay(seed, row)
    mask = np.asarray(row["native"]["convective_mask"])
    trial = row["path"]
    require(n == len(mask)+1 and trial[-1]["mask"] == mask.tolist() and row["native"]["converged"],
            "Unmatched solution")

    def active(matrix):
        flux, excess = np.split(np.asarray(matrix)[:, :n], [n])
        return np.vstack((flux[0], np.where(mask[:, None], excess, flux[1:])))

    def radius(matrix):
        # The error map is I - M^{-1} J. Avoid forming the inverse for the check.
        m = active(matrix)
        direct = reference.radius(matrix, row["jacobian"], mask)
        independent = max(abs(eigvals(m-active(row["jacobian"]), m)))
        require(np.isclose(direct, independent, rtol=1.e-7, atol=1.e-9), "Disagreeing local radii")
        return direct

    first = trial[:6]
    return dict(parameters=row["parameters"], steps=count, active=np.flatnonzero(mask).tolist(),
                same_mask=all(r["mask"] == mask.tolist() for r in trial),
                nominal_radius=radius(seed[3]), predictor_radius=radius(row["predictor_jacobian"]),
                first_error_K=first[0]["error_K"], last_error_K=first[-1]["error_K"],
                initial_decrease=all(a["error_K"] > b["error_K"] for a, b in zip(first, first[1:])))


def review(conditional, fixed):
    archive, groups = {}, {}

    def register(item):
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Conflicting source")
        return key

    for path in (__file__, reference.__file__, current.__file__):
        register(pin(path))
    for name, path in (("conditional", conditional), ("fixed", fixed)):
        record = current.initial.STUDY/(name+".json")
        register(pin(record))
        data = read(record)
        for k, v in data["archive"].items():
            register(dict(path=ROOT/k, sha256=v))
        rows = current.initial.audit.continuation.read_rows(path)
        initial = rows[0]
        require(data["numerical_replay_passed"] and data["candidate_data"]
                and data["archive"][register(pin(path))] == pin(path)["sha256"]
                and rows[-1]["event"] == "complete"
                and initial["report"]["observation_sha256"] == data["observation_sha256"], "Different pilot")
        seed = tuple(map(np.array, (initial["x"], initial["report"]["parameters"],
                                    initial["q"], initial["matrix"], initial["mask"])))
        results = [compare(seed, row) for row in rows if row["event"] == "root"]
        require(len(results) == data["independent_states"] and [r["parameters"] for r in results]
                == [r["parameters"] for r in data["states"]], "Unpaired measurements")
        groups[name] = results
    return dict(schema="exojax.p7-chords/1", archive=archive, states=groups,
        scope="Local error propagation with the final active set held fixed. Each pilot counts its own requests.",
        global_contraction_verified=False, solver_modified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("conditional", type=Path)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = review(args.conditional, args.fixed)
    with args.output.open("x") as stream:
        print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True), file=stream)
    for k, values in result["states"].items():
        print(k, len(values), min(r["nominal_radius"] for r in values),
              max(r["predictor_radius"] for r in values))
