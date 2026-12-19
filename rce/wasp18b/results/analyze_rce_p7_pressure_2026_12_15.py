"""Replay the candidate pressure experiments and compare the measured responses."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import measure_rce_p7_pressure_2026_12_15 as trial
from measure_rce_p7_pressure_2026_12_15 import ROOT, current, job, pilot, pin, require, verify

KEYS = ("runtime", "parameters", "sigma", "observation_sha256", "prior_lower", "prior_upper",
        "internal_flux", "manifest")


def solution(a, x, layers, internal, matrices, root, actions):
    n = layers+1
    t = np.asarray(root["temperature"])
    mask = np.asarray(root["native"]["convective_mask"])
    native = root["native"]
    require(root["event"] == "root" and np.array_equal(root["parameters"], a.p)
            and native["converged"] and native["status"] == native["iterations"] == 0
            and native["domain_valid"] and native["physics_valid"]
            and np.array_equal(t, native["temperature"]+[native["bottom_temperature"]])
            and np.all((1500. <= t) & (t <= 4500.)) and t.shape == (n,), "Invalid equilibrium")
    with patch.object(current, "predict", lambda *_: (x.copy(), np.zeros(layers, dtype=bool))):
        iterations = current.replay(None, root)
    path = root["path"]
    points = [path[0], *[r for r in path if r["derivative"]], dict(x=np.log(t), q=root["q"])]
    measured = [root["predictor_jacobian"], *root["refreshed"], root["jacobian"]]
    errors = []
    for row, point, j in zip(matrices, points, measured, strict=True):
        expected = np.asarray(j)[:, :n]@np.cos(np.arange(n))
        error = trial.compare(row["q"], row["value"], expected, row["response"])
        require(row["event"] == "matrix" and row["check"] == error and row["jacobian"] == j
                and np.array_equal(row["x"], point["x"]) and np.max(abs(np.subtract(row["q"], point["q"]))) < .001,
                "Unpaired matrix")
        errors.append(error)
    require(np.array_equal(matrices[0]["q"], root["predictor_q"])
            and np.array_equal(mask, path[-1]["mask"]) and np.max(abs(np.exp(path[-1]["x"])-t)) < 1.e-9,
            "Changed solution or predictor")
    q, matrix = np.asarray(root["q"]), np.asarray(root["jacobian"])
    flux = np.asarray(native["radiative_flux"])
    difference = float(max(abs(q[:n]-(flux-internal))))
    balance = float(max(abs(flux+native["convective_flux"]-internal)))
    dt, _, margin, defect = job.response(q, matrix, mask, t)
    require(difference == root["flux_error"] and difference <= .001 and balance <= .1
            and max(abs(q[n:]-native["stability_residual"])) < 1.e-8
            and margin == root["margin"] and defect == root["defect"]
            and np.array_equal(dt, root["temperature_response"]), "Changed implicit response")
    for k, (v, row) in enumerate(zip(trial.directions(t, dt), actions, strict=True)):
        error = trial.compare(q, row["value"], matrix@v, row["response"])
        require(row["event"] == "direction" and row["index"] == k and row["check"] == error
                and np.array_equal(row["direction"], v), "Changed joint derivative")
        errors.append(error)
    return dict(layers=layers, active=np.flatnonzero(mask).tolist(), balance=balance, flux_difference=difference,
                margin=margin, defect=defect, comparisons=errors, iterations=iterations)


def check(path, layers, register):
    a, meta, case, nodes, x, files = trial.design(layers)
    before = pin(path)
    first, *matrices, root, u, v, w, spectrum, cell, last = map(json.loads, path.read_text().splitlines())
    require(first["event"] == "model" and np.array_equal(first["x"], x)
            and np.array_equal(first["parameters"], a.p) and last["event"] == "complete", "Incomplete trial")
    for r in (first["report"], last["report"]):
        require(r["case"] == case and r["scope"] == trial.SCOPE and r["inputs"] == files
                and np.array_equal(nodes, r["pressure_nodes_bar"]) and r["variant_gas_restored"]
                and np.allclose(nodes, r["nodes"], rtol=1.e-12, atol=0.)
                and r["nodes"] == first["report"]["nodes"]
                and r["gas_binding_restored"] and r["chemical_retry"] == pin(pilot.gas.CONTROL)
                and all(r[k] == meta[k] for k in KEYS), "Changed numerical model")
    r = last["report"]
    source = r["cell_source_reconstruction"]
    require(r["coefficient_compatibility"]["reads"] == 2*672
            and source["restored"] and source["helper"] == pin(trial.source.cell.__file__)
            and source["driver"] == pin(trial.source.__file__) and source["finite_grid_thermal_reconstruction_changed"]
            and r["layer_bounded_opacity_adapter"]["layer_batch"] == 8
            and all(r[k]["restored"] for k in ("execution_adapter", "merged_continuation_execution",
                "diffgrid_compatibility", "coefficient_compatibility", "layer_bounded_opacity_adapter")),
            "Column preparation or cleanup mismatch")
    state = solution(a, x, layers, meta["internal_flux"], matrices, root, [u, v, w])
    def observation(record, kind):
        require(record["event"] == kind, "Unexpected source")
        bank = {}
        pilot.accept([a.p], record["prediction"], record["response"], record["diagnostics"], bank)
        return bank[tuple(a.p)]

    f, j = observation(spectrum, "spectrum")
    changed = observation(cell, "cell")
    state["source_change"] = compare(a, (f, j), changed)
    residual = (a.observed-f)/a.sigma
    state.update(chi_square=float(residual@residual), score=(j.T@(residual/a.sigma)).tolist())
    for item in [before, *files, r["manifest"], pin(__file__)]:
        register(item)
    return a, state, nodes, root, (f, j)


def compare(a, first, second):
    (f0, j0), (f1, j1) = first, second
    delta = (f1-f0)/a.sigma
    relative = np.linalg.norm((j1-j0)/a.sigma[:, None], axis=0)/np.maximum(
        1., np.linalg.norm(j0/a.sigma[:, None], axis=0))
    score = [j.T@((a.observed-f)/a.sigma**2) for f, j in (first, second)]
    residual = (a.observed-f0)/a.sigma
    return dict(maximum_bin_sigma=float(max(abs(delta))), norm_sigma=float(np.linalg.norm(delta)),
                relative_response=relative.tolist(), log_ratio=float((residual-.5*delta)@delta),
                score_change=(score[1]-score[0]).tolist(),
                spectral_budget=bool(max(abs(delta)) < .1 and np.linalg.norm(delta) < .3))


def analyze(paths):
    archive, rows, values, probes = {}, [], [], []

    def register(item):
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Conflicting evidence")

    require(1 <= len(paths) <= 3, "Expected an ordered pressure series")
    for layers, path in zip(trial.LAYERS[:len(paths)], paths, strict=True):
        a, state, nodes, root, measurement = check(path, layers, register)
        if not rows:
            replay = compare(a, (a.prediction, a.j7), measurement)
            replay["temperature_K"] = float(max(abs(a.t-root["temperature"])))
            replay["temperature_scaled"] = float(np.max(abs(a.dt7-root["temperature_response"])/
                (.005+.005*abs(a.dt7))))
            require(replay["temperature_K"] < .05 and replay["temperature_scaled"] <= 1.
                    and replay["maximum_bin_sigma"] < 1.e-6 and max(replay["relative_response"]) < 1.e-4
                    and not state["active"], "Failed independent 32-layer reference")
        for prior, seen in zip(rows, values, strict=True):
            probes.append(dict(first=prior["layers"], second=layers, **compare(a, seen, measurement)))
        rows.append(state)
        values.append(measurement)
    return dict(schema="exojax.p7-candidate-pressure/1", archive=archive, parameters=a.p.tolist(),
                scope=trial.SCOPE, replay=replay, comparisons=probes, states=rows, complete=len(paths) == 3,
                prior_certified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--receipt", type=Path, help="Archive the validated prefix for a matched-grid comparison")
    args = parser.parse_args()
    result = analyze(args.paths)
    if args.receipt:
        with args.receipt.open("x") as stream:
            print(json.dumps(dict(result, source=pin(args.paths[-1])), indent=2, sort_keys=True, allow_nan=False),
                  file=stream)
    if args.output:
        require(result["complete"], "Incomplete pressure series")
        with args.output.open("x") as stream:
            print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=stream)
    print(result["replay"], result["comparisons"])
