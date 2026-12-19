"""Recheck the transfer, active rows and linear response envelope without a solve."""

import argparse
import json
from pathlib import Path

import numpy as np

import measure_rce_p7_ties_2026_12_15 as test
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


def analyze(path, evidence, source):
    saved = read(path)
    cases, files = test.inputs(evidence, source)
    archive = {}
    require(saved["status"] == saved["stage"] == "complete" and saved["inputs"] == files
            and saved["restored"] and saved["gas_binding_restored"] and saved["seconds"] < 27000.
            and all(saved[k]["restored"] for k in (
                "execution_adapter", "merged_continuation_execution", "diffgrid_compatibility"))
            and not saved["strict_smoothness_certified"], "Incomplete physical record")
    for item in [*files, saved["manifest"], pin(path), pin(__file__)]:
        rel = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(rel, item["sha256"]) == item["sha256"], "Conflicting pins")
    outcomes = []
    for data, row in zip(cases, saved["results"], strict=True):
        result = test.analyze(data, row["bands"])
        require(len(row["bands"]) == 22 and result == row["comparison"] and data["name"] == row["name"],
                "Different input or output")
        margins = row["margins"]
        require(margins["domain_K"] > 0 and min(margins["table_knots_K"].values()) > 0, "Different switch")
        # Reconstruct the implicit inequality in physical temperature units.
        n = len(data["t"])
        mask = np.r_[False, data["mask"]]
        delta = np.sum([s["radii"] for s in row["bands"]], axis=0)
        require(np.all(delta >= 0.) and np.all(delta[:, [n-1, -1]] == 0.),
                "A bottom or irradiation slope was attributed to molecular opacity")
        delta[mask, :] = 0.
        matrix = np.asarray(data["matrix"])*.1
        u = abs(np.linalg.inv(matrix[:, :n]))
        x = np.asarray(data["response"])
        diff = (abs(matrix[:, :n]@x+matrix[:, n:])+delta[:, :n]@abs(x)+delta[:, n:])
        radius = np.linalg.solve(np.eye(n)-u@delta[:, :n], u@diff)
        # Changing the units changes roundoff in A X + B. Bound that part
        # independently by the absolute floating-point products.
        scale = abs(matrix[:, :n])@abs(x)+abs(matrix[:, n:])
        roundoff = np.linalg.solve(np.eye(n)-u@delta[:, :n],
                                    u@(8*n*np.finfo(float).eps*scale))
        peak = (data["t"][:,None]*radius).max(axis=0)
        lim = (data["t"][:,None]*roundoff).max(axis=0)
        require(np.all(abs(peak-result["temperature_bound_K_per_parameter"]) <= lim)
                and np.all(np.isfinite(peak)), "Inconsistent bound")
        outcomes.append(dict(result, active_edges=(1+np.flatnonzero(data["mask"])).tolist(),
                             margin_K=min(margins["table_knots_K"].values())))
    return dict(schema="exojax.p7-ordering/1", archive=archive, cases=outcomes,
                scope="Exact equal-depth groups with fixed probabilities and a fixed active set.",
                limitations="Convex rebinning at fixed primals. Excludes roundoff and crossings at finite steps.",
                assumed_differentiable=False, all_below=all(r["below_tolerances"] for r in outcomes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurement", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    out = analyze(args.measurement, args.archive, args.source)
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False), file=stream)
    print(out["all_below"], len(out["cases"]), max(max(r["normalized_defect"]) for r in out["cases"]))
