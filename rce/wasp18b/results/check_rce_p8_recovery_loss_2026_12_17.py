"""Bound the nonlinear loss at the injected C/O by a feasible measured point.

The linear profile permits unrestricted changes in the nuisance directions,
so imposing the original bounds could only increase its minimum.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from replay_rce_p8_requests_2026_12_15 import ROOT, STUDY, digest, name, require, reviewed
import check_rce_p8_local_recovery_2026_12_15 as fit


def compare(point, spectrum, jac, truth, signal, noisy, sigma):
    """Measure both losses relative to the same endpoint, in chi square."""
    r = (spectrum-noisy)/sigma
    a = jac/sigma[:, None]
    q, t = np.linalg.qr(a)
    require(a.shape == (121, 3) and np.linalg.matrix_rank(t) == 3 and r.shape == (121,), "Singular fit or wrong grid")
    delta = truth-point
    full = np.linalg.solve(t, -q.T@r)
    # Fit the other two coordinates with C/O fixed to its injected value.
    change = a[:, 1]*delta[1]
    b = a[:, [0, 2]]
    reduced = np.linalg.lstsq(b, -r-change, rcond=None)[0]
    restricted = r+change+b@reduced
    improvement = np.linalg.norm(q.T@r)**2
    linear = restricted@restricted-r@r
    # Alternatively constrain one coordinate of the full least squares solution.
    std = np.linalg.norm(np.linalg.solve(t.T, np.eye(3)[1]))
    via_covariance = ((delta[1]-full[1])/std)**2-improvement
    require(abs(via_covariance-linear) < 1.e-8 and np.max(abs(b.T@restricted)) < 1.e-8,
            "Inconsistent nuisance minimization")
    exact = (signal-noisy)/sigma
    bound = (exact-r)@(exact+r)
    return dict(point=point.tolist(), chi_square=float(r@r), c_o_std=float(std), c_o_shift=float(-delta[1]/std),
                projected_norm=float(np.sqrt(improvement)), linear_minimum=float(linear),
                independent_minimum=float(via_covariance), feasible_nonlinear=float(bound),
                minimum_difference=float(linear-bound), linear_nuisance_step=reduced.tolist())


def review():
    record = STUDY/"local_recovery.json"
    data = reviewed(record)
    require(data["status"] == "complete" and data["layers"] == 122 and data["seed"] == fit.SEED
            and not data["full_recovery_verified"], "Missing local measurements")
    archive = {name(p): digest(p) for p in (record, __file__, fit.__file__)}
    bank = {}
    for key, expected in data["archive"].items():
        if not key.endswith("_p7.npz") or not ("_pressure_2026_12_15_122_" in key or "_recovery_" in key):
            continue
        archive[key] = digest(ROOT/key)
        require(archive[key] == expected, "Changed physical response")
        with np.load(ROOT/key) as z:
            x = tuple(z["parameters"][0])
            require(x not in bank, "Duplicate measurement")
            bank[x] = z["prediction"][0], z["spectral_jacobian"], z["sigma"]
    truth = np.array(data["truth"])
    signal, _, sigma = bank.pop(tuple(truth))
    require(set(bank) == {tuple(row["parameters"]) for row in data["measurements"]} and
            all(np.array_equal(v[-1], sigma) for v in bank.values()), "Wrong data or noise")
    noisy = fit.observations(signal, sigma)[1][1]
    case, = [t for t in data["tests"] if t["noise"] == "supplied"]
    results = []
    for run in case["runs"]:
        point = np.array(run["parameters"])
        final = run["history"][-1]
        require(final["accepted"] and final["point"] == run["parameters"] and final["fraction"] <= 1.e-4,
                "Unfinished fit")
        f, j, _ = bank[tuple(point)]
        loss = compare(point, f, j, truth, signal, noisy, sigma)
        require(abs(loss["chi_square"]-run["chi_square"]) < 1.e-9 and loss["projected_norm"] <= .001
                and abs(loss["projected_norm"]-final["predicted_norm"]) < 1.e-9
                and abs(loss["c_o_shift"]-run["uncertainty"]["truth_offset_over_std"][1]) < 1.e-8,
                "Different endpoint or covariance")
        results.append(loss)
    require(len(results) == 2 and len({tuple(r["history"][0]["point"]) for r in case["runs"]}) == 2, "Missing fit")
    return dict(schema="exojax.p8-recovery-loss/1", archive=archive, truth=truth.tolist(),
                tests=results, original_recovery_passed=data["passed"],
                scope="Loss at known C/O relative to each measured synthetic fit. No coverage or mixing claim.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = review()
    if args.output:
        with args.output.open("x") as file:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=file)
    for row in result["tests"]:
        print(row["c_o_shift"], row["linear_minimum"], row["feasible_nonlinear"])
