"""Measure local energy modes and check the iterative P8 temperature derivative.

Use the certified P7 matrices on all three pressure grids. On the finest
grid, build an independent dense matrix at the exact corrected P8 state.
Only the equilibrium center is repeated. The original measurements retain
their four nonlinear tests, spectral checks and responses.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import analyze_rce_p8_energy_2026_12_15 as receipts
import measure_rce_p8_front_response_2026_12_15 as front
import measure_rce_p8_pressure_2026_12_15 as column
from measure_rce_p8_front_response_2026_12_15 import (
    ROOT, checked, dense, execute, physical, pin, read, require, verify,
)


STUDY = ROOT/"mceg/studies/wasp18b"
PREFIX = "results/rce_p8_candidate_energy_2026_12_15"
BASE = ROOT/"results/rce_p8_pressure_2026_12_15_122_p7_root.json"
PROOF = BASE.with_name(BASE.stem+"_audit.json")
SERIES = STUDY/"candidate_grids.json"
LAYERS = 122
SCHEMA = "exojax.candidate-energy/1"
FILES = [*column.FILES, __file__, front.__file__, receipts.__file__, dense.energy.stability.__file__]


def rates(a, x, mask, matrix):
    """Compare the physical operator and its capacity-weighted representation."""
    case = a.saved["variant_case"]
    red = dense.energy.stability.reduce_energy(matrix, x, a.saved["pressure_nodes_bar"],
        case["pressure_boundaries_bar"], a.config["column"]["settings"]["gravity_cgs"], 1.e4, mask)
    scale = np.sqrt(red.group_capacity)
    b = red.operator*scale[:, None]/scale
    v = np.linalg.eigvals(red.operator)
    slow = float(v.real.max())
    mu = float(np.linalg.eigvalsh((b+b.T)/2)[-1])
    np.testing.assert_allclose(np.linalg.eigvals(b).real.max(), slow, atol=1.e-14, rtol=1.e-6)
    require(len(v) == a.layers-int(mask.sum()) and np.isfinite(v).all() and slow <= mu+1.e-14,
            "Invalid local energy operator")
    result = dict(red.checks, modes=len(v), unstable=int((v.real >= 0.).sum()),
                  slowest_per_s=slow, maximum_norm_rate_per_s=mu)
    if slow < 0.:
        result["decay_days"] = -1./slow/86400.
    return result


def references():
    report = STUDY/"pressure.json"
    d = read(report)
    archive = dict(d["archive"])
    require(d["complete"] and [s["layers"] for s in d["states"]] == list(column.LAYERS),
            "Incomplete P7 series")
    rows = []
    for n in column.LAYERS:
        a = column.anchor(n)
        source = a.descriptor["source"]
        require(archive[str(verify(source).relative_to(ROOT))] == source["sha256"], "Unverified profile")
        rows.append(rates(a, a.x, a.mask, a.jac))
        path = verify(a.descriptor["audit"])
        archive[str(path.relative_to(ROOT))] = pin(path)["sha256"]
    for file in (report, *FILES):
        p = Path(file).resolve()
        digest = pin(p)["sha256"]
        require(archive.setdefault(str(p.relative_to(ROOT)), digest) == digest, "Changed implementation")
    return dict(schema=SCHEMA, archive=archive, layers=list(column.LAYERS), reference=rows,
                parameters=a.p.tolist(), scope="P7 linearized entropy evolution under fixed forcing.")


def anchor():
    a = column.anchor(LAYERS)
    series, root, proof = map(read, (SERIES, BASE, PROOF))
    entries = [pin(f) for f in (BASE, PROOF, verify(root["measurements"]))]
    for entry in entries:
        require(series["archive"][str(verify(entry).relative_to(ROOT))] == entry["sha256"], "Unpaired response")
    require(series["all_responses_verified"] and series["completed_grids"] == list(column.LAYERS)
            and proof["root_verified"] and proof["evidence_audit_passed"] and pin(BASE) in proof["inputs"]
            and proof["comparison"] == root["comparison"] and root["comparison"]["passed"]
            and root["layers"] == LAYERS and root["model_fingerprint"] == a.saved["model_fingerprint"]
            and root["variant_case"] == a.saved["variant_case"]
            and root["fixed_parameters"] == series["parameters"] == a.p.tolist(), "Wrong P8 reference")
    row = root["points"][0]
    a.x = np.asarray(row["path"][-1]["x"])
    a.t, a.mask = np.asarray(row["temperature_K"]), np.array(row["mask"])
    require(np.array_equal(a.t, np.exp(a.x)) and row["native_state"]["iterations"] == 0
            and row["native_state"]["converged"] and np.array_equal(a.mask, row["native_state"]["convective_mask"]),
            "Changed center")
    a.descriptor = dict(source=pin(BASE), audit=pin(PROOF))
    a.inputs = checked.setup.unique_inputs([*a.inputs, *entries, pin(SERIES), *map(pin, FILES)])
    return a, row["path"][-1], root["measurements"]


def run(args, report, save):
    a, old, _ = anchor()
    args.request = BASE
    report.update(points=[], layers=LAYERS, fixed_parameters=a.p.tolist())
    with column.prepared(a, args, report, save) as phys:
        report["scope"] = "Dense derivative at the previously certified corrected candidate."
        q = np.asarray(report["fixed_temperature"])
        require(np.max(abs(q-old["q"])) < .001, "Changed central flux")
        center = dict(index=0, path=[dict(x=a.x.tolist(), q=q.tolist())], parameters=a.p.tolist(),
                      temperature_K=a.t.tolist(), mask=a.mask.tolist())
        report["points"].append(center)
        with patch.object(dense, "linear_energy", rates):
            dense.response(a, phys, a.p, center, args, report)
        original = dense.protocol.independent_fluxes
        with patch.object(dense.protocol, "independent_fluxes", column.matched.blocks.reuse(original)):
            physical.certify(phys, args, report)
        require(dense.protocol.independent_fluxes is original, "Unrestored independent sum")
        report["shared_execution_restored"] = True


def responses(matrix, fresh, earlier):
    """Use the dense derivative to reproduce all earlier joint actions."""
    with np.load(verify(fresh)) as u, np.load(verify(earlier)) as v:
        dt, iterative = u["temperature_response"], v["temperature_response"]
        jac = np.column_stack((matrix, u["forcing"]))
        vectors, actions = v["directions"], v["tangents"]
        require(np.array_equal(u["mask"], v["mask"]) and len(vectors) >= 6, "Unpaired sensitivities")
        change = vectors@jac.T-actions
        error = abs(change)/(1.e-4+1.e-4*(abs(vectors)@abs(jac.T)))
        difference = abs(dt-iterative)/(.005+.005*abs(dt))
        require(np.max(error) <= 1. and np.max(difference) <= 1., "Derivative mismatch")
        return dict(actions=len(vectors), action_scaled=float(error.max()),
                    response_scaled=np.max(difference, axis=0).tolist(),
                    response_absolute_K=np.max(abs(dt-iterative), axis=0).tolist())


def audit(path):
    a, old, previous = anchor()
    saved = read(path)
    require(saved["schema_version"] == SCHEMA and saved["shared_execution_restored"]
            and saved["status"] == "complete" and saved["fixed_parameters"] == a.p.tolist()
            and saved["layers"] == LAYERS and saved["pressure_nodes_bar"] == a.saved["pressure_nodes_bar"],
            "Different energy experiment")
    engine, flux = physical.physical_audit(a, saved, FILES)
    point, = saved["points"]
    item, = point["path"]
    require(np.array_equal(item["x"], a.x) and point["parameters"] == a.p.tolist()
            and np.array_equal(point["temperature_K"], a.t) and np.array_equal(point["mask"], a.mask)
            and item["q"] == saved["fixed_temperature"] and np.max(abs(np.array(item["q"])-old["q"])) < .001
            and max(saved["parameter_jvp_checks"]) <= 1. and point["native_state"]["iterations"] == 0
            and point["native_state"]["converged"], "Unverified center")
    with patch.object(dense, "linear_energy", rates):
        matrix = front.check_matrix(a, saved, engine)
    checks = responses(matrix, saved["measurements"], previous)
    error, = physical.flux_errors(saved, flux)
    require(error <= .1 and len(saved["independent_spectral_blocks"]) == 65, "Flux check failed")
    inputs = [*a.inputs, pin(path), saved["temperature_matrix"], saved["measurements"],
              saved["independent_measurements"], saved["physical_batch_controls"]["measurements"],
              *[r["measurements"] for r in saved["temperature_jvp_checks"]]]
    return dict(evidence_audit_passed=True, inputs=checked.setup.unique_inputs(inputs),
                checks=checks, thermal=saved["thermal"], independent_flux_error_cgs=error,
                blocks=column.matched.blocks.validate(saved), parameter_jvp=saved["parameter_jvp_checks"])


def review():
    archive = {}
    status = ROOT/(PREFIX+"_status.json")
    d = read(status)
    plan = read(verify(d["plan"]))
    require(d["status"] == "complete" and d["completed_stages"] == ["a", "a_audit"]
            and plan["drivers"]["review"] == pin(__file__), "Incomplete run")
    path, proof = receipts.paired(PREFIX, "a", archive)
    result = audit(path)
    require(all(proof[k] == v for k, v in result.items()), "Changed audit")
    for entry in (pin(status), d["plan"], *plan["inputs"], *result.pop("inputs")):
        key = str(verify(entry).relative_to(ROOT))
        require(archive.setdefault(key, entry["sha256"]) == entry["sha256"], "Conflicting inputs")
    return dict(schema=SCHEMA, archive=archive, model=read(SERIES)["model"], layers=LAYERS,
                scope="P8 linearized energy and independent response comparison at the fixed candidate.",
                prior_verified=False, hmc_ready=False, **result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("reference", "controls", "run", "audit", "review"), required=True)
    parser.add_argument("--branch", choices=("a",))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    if args.mode == "run":
        execute(args, SCHEMA, run, FILES)
    else:
        if args.mode == "reference":
            result = references()
        elif args.mode == "controls":
            a, _, _ = anchor()
            result = column.matched.controls(column.anchor(LAYERS))
            result["inputs"] = checked.setup.unique_inputs([*result["inputs"], *a.inputs])
        elif args.mode == "review":
            result = review()
        else:
            result = dict(audit(args.source), status="complete", hmc_ready=False)
        with args.output.open("x") as out:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=out)
        print({k: v for k, v in result.items() if k not in ("archive", "inputs", "blocks")})
