"""Use the P8 source for both sides of the resolved replay at fixed pressure.

The two P7 observation calculations share the same equilibrium. Only their
thermal source differs. The corrected model must reproduce the P7 calculation
with the cell source before its own equilibrium response can be used.
"""

import argparse
from contextlib import contextmanager
import ctypes
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import measure_rce_p8_matched_2026_12_15 as matched
from measure_rce_p8_matched_2026_12_15 import ROOT, checked, grid, pin, read, require, verify


LAYERS = (32, 62, 122)
FILES = [*matched.FILES, __file__]
SCHEMA = "exojax.p8-pressure-root/1"
RESPONSE = "exojax.p8-pressure-response/1"


def reference(a, layers, raw, proof, audit):
    n = layers+1
    first, *_, row, u, v, w, native, cell, last = raw
    r, record = last["report"], first["report"]
    source = read(matched.OBSERVED)["cell_source_reconstruction"]
    case = r["case"]
    nodes = r["nodes"]
    require(first["event"] == "model" and last["event"] == "complete" and row["event"] == "root"
            and record["nodes"] == nodes and record["case"] == case and r["inputs"] == record["inputs"]
            and all(t["event"] == "direction" for t in (u, v, w))
            and np.array_equal(row["parameters"], a.p) and row["native"]["converged"]
            and row["native"]["status"] == row["native"]["iterations"] == 0
            and row["margin"] > 1. and row["native"]["physics_valid"] and row["native"]["domain_valid"]
            and r["observation_sha256"] == read(checked.ARCHIVE)["observation"] and np.array_equal(a.sigma, r["sigma"])
            and r["internal_flux"] == a.saved["internal_flux_cgs"], "Different candidate")
    require(len(nodes) == len(case["pressure_boundaries_bar"]) == n
            and case["comparison_boundaries_bar"] == a.saved["variant_case"]["pressure_boundaries_bar"]
            and case["inner_split_factor"] == (layers-2)//30 and case["pressure_resample"] == (layers != 32)
            and np.allclose(nodes[:-1], case["pressure_centers_bar"], rtol=1.e-12, atol=0.)
            and nodes[-1] == case["pressure_boundaries_bar"][-1], "Different endpoint or pressure model")
    for result, name in ((native, "spectrum"), (cell, "cell")):
        d = result["diagnostics"]
        require(result["event"] == name and d["all_chunk_coefficients_verified"] and d["chunk_count"] == 84
                and d["resolving_power"] == 700. and not np.any(d["splitting_clip_counts"])
                and np.shape(result["prediction"]) == (1, 121) and np.shape(result["response"]) == (1, 121, 3)
                and np.isfinite(result["prediction"]).all() and np.isfinite(result["response"]).all(),
                "Missing paired observations")
    require(all(source[key] == r["cell_source_reconstruction"][key] for key in ("driver", "helper"))
            and source["restored"] and r["cell_source_reconstruction"]["restored"], "Different source")
    a.target.update(pressure_nodes_bar=nodes, variant_case=case, factor=case["inner_split_factor"])
    a.saved.update(pressure_nodes_bar=nodes, variant_case=case)
    require(a.saved["model_fingerprint"] == checked.common.corrected.fingerprint(a.target, read(checked.common.MODEL)),
            "Pressure change modified physical inputs")
    a.layers = layers
    a.descriptor = dict(source=proof["source"], audit=audit)
    a.inputs = checked.setup.unique_inputs([*a.inputs, *a.descriptor.values(), *map(pin, FILES)])
    a.t = np.asarray(row["temperature"])
    a.x, a.mask, a.q = np.log(a.t), np.asarray(row["native"]["convective_mask"]), np.asarray(row["q"])
    matrix = np.asarray(row["jacobian"])
    require(matrix.shape == (2*n-1, n+3) and np.isfinite(matrix).all()
            and np.array_equal(a.t, row["native"]["temperature"]+[row["native"]["bottom_temperature"]]),
            "Different pressure profile")
    a.jac, a.forcing = matrix[:, :n], matrix[:, n:]
    a.dt7 = np.asarray(row["temperature_response"])
    a.default, a.default_jac = np.array(native["prediction"][0]), np.array(native["response"][0])
    a.prediction, a.j7 = np.array(cell["prediction"][0]), np.array(cell["response"][0])
    return a


def anchor(layers):
    path = ROOT/f"results/rce_p7_pressure_2026_12_15_{layers}_audit.json"
    proof = read(path)
    source = verify(proof["source"])
    require(proof["schema"] == "exojax.p7-candidate-pressure/1"
            and proof["archive"][str(source.relative_to(ROOT))] == proof["source"]["sha256"]
            and [r["layers"] for r in proof["states"]] == list(LAYERS[:LAYERS.index(layers)+1])
            and proof["replay"]["maximum_bin_sigma"] < 1.e-6
            and max(proof["replay"]["relative_response"]) < 1.e-4, "Invalid P7 comparison")
    for key, digest in proof["archive"].items():
        verify(dict(path=str(ROOT/key), sha256=digest))
    raw = list(map(json.loads, source.read_text().splitlines()))
    return reference(matched.anchor(), layers, raw, proof, pin(path))


def request(a):
    return dict(matched.request(a), layers=a.layers, reference=a.descriptor, observation_source="cell")


def load(path):
    saved = read(path)
    a = anchor(saved["layers"])
    require(saved == request(a), "Different pressure comparison")
    return a


@contextmanager
def prepared(a, args, report, save):
    import jax
    import jax.numpy as jnp

    start = perf_counter()
    require(jax.default_backend() == "gpu" and jax.config.x64_enabled and 0 < args.max_seconds <= 25800
            and ctypes.CDLL(None, use_errno=True).prctl(41, 1, 0, 0, 0) == 0, "Bounded GPU float64")
    physics = checked.common.corrected.load_physics()
    engine = physics.engine
    engine.stream.controlled()
    with engine.stream.memory.configured({}):
        for item in a.saved["inputs"]:
            verify(item)
    report.update(physics.pilot.setup_metadata(a.target))
    report.update(status="running", source_profile=a.descriptor["source"], source_profile_audit=a.descriptor["audit"],
        branch=a.branch, model_fingerprint=a.saved["model_fingerprint"], hmc_ready=False,
        inputs=checked.setup.unique_inputs([*report["inputs"], *a.inputs, pin(args.request)]),
        scope="Transfer of the candidate P7 profile to corrected P8 radiation on the same pressure grid.")

    def checkpoint(stage):
        report.update(stage=stage, elapsed_seconds=perf_counter()-start)
        save()
        print(stage, round(report["elapsed_seconds"], 1), flush=True)
        require(not args.stop_file.exists() and perf_counter()-start < args.max_seconds, "Stopped at checkpoint")

    checkpoint("loading")
    with checked.common.corrected.prepared_physics(physics, a.target, read(checked.common.MODEL),
                                                    report, checkpoint) as (column, context, views):
        require(column.settings.gravity_cgs == a.config["column"]["settings"]["gravity_cgs"]
                and column.entropy.entropy_scale == 1.e4 and column.pressure.size == a.layers
                and np.array_equal(column.temperature_range, a.saved["temperature_range_K"]), "Changed physics")

        def forward(x, p):
            t = jnp.exp(x)
            state = column.evaluate(t[:-1], t[-1], p)
            return jnp.r_[state.net_flux-column.internal_flux, state.stability_excess], state.physics_valid

        bound = context.bind(forward, column)
        report["evaluation"] = engine.checked_binding(bound, column, views)

        def evaluate(x, p):
            lo, hi = column.temperature_range
            require(np.all((x >= np.log(lo)) & (x <= np.log(hi))) and np.all(p >= a.config["prior_lower"])
                    and np.all(p <= a.config["prior_upper"]), "Invalid matched inputs")
            q, ok = jax.block_until_ready(bound(jnp.asarray(x), jnp.asarray(p)))
            require(ok and np.all(np.isfinite(q)), "Invalid matched evaluation")
            return np.asarray(q)

        fixed = evaluate(a.x, a.p)
        report.update(fixed_temperature=fixed.tolist(), p7_residual=a.q.tolist())
        checkpoint("fixed_temperature")
        yield SimpleNamespace(column=column, context=context, views=views, physics=physics,
                              checkpoint=checkpoint, evaluate=evaluate)
        central = report["points"][0]
        report.update(anchor_replay_error=float(np.max(abs(fixed-central["path"][0]["q"]))),
                      changed_interfaces=(1+np.flatnonzero(a.mask != central["mask"])).tolist())
    engine.contexts_restored(report)
    report.update(status="complete", stage="complete", elapsed_seconds=perf_counter()-start, contexts_restored=True)


@contextmanager
def configured():
    """Preserve the matched solve, independent flux audit and common response tests."""
    with matched.configured(), patch.object(matched, "load", load), \
            patch.multiple(grid, load=load, FILES=FILES, SCHEMA=SCHEMA, RESPONSE=RESPONSE), \
            patch.object(checked, "prepared", prepared):
        yield


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("run", "audit-root", "spectrum", "audit-spectrum"), required=True)
    parser.add_argument("--branch", choices=("p7",))
    parser.add_argument("--request", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--audit", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--max-seconds", type=float, default=10800)
    args = parser.parse_args()
    with configured():
        if args.mode == "run":
            grid.execute(args, SCHEMA, matched.run, FILES)
        elif args.mode == "spectrum":
            grid.execute(args, RESPONSE, grid.spectrum, FILES)
        else:
            proof = (matched.audit if args.mode == "audit-root" else grid.audit_spectrum)(args.source)
            with args.output.open("x") as stream:
                print(json.dumps(dict(proof, status="complete", hmc_ready=False),
                                 indent=2, allow_nan=False), file=stream)
