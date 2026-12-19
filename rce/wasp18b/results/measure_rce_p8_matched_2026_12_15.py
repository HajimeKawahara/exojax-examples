"""Apply the corrected broadband calculation at the candidate on the P7 grid.

The earlier atmosphere supplies the starting temperature and a preconditioner.
The source has a separate fingerprint at the new composition and irradiation.
No label of a fine-grid branch is assigned to the returned root.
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

import measure_rce_p8_common_grid_2026_12_15 as grid
import _rce_p8_independent_2026_12_15 as blocks
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


checked, dense = grid.checked, grid.dense
STUDY = ROOT / "mceg/studies/wasp18b"
CONTROL = STUDY / "candidate.json"
OBSERVED = ROOT / "results/rce_p8_corrected_checks_2026-12-06_a_spectrum.json"
FILES = [*grid.FILES, grid.__file__, __file__, blocks.__file__, OBSERVED]
SCHEMA = "exojax.matched-p8-root/1"
RESPONSE = "exojax.matched-p8-response/1"


def reference(path, audit):
    """The original 32 pressure centers and fixed inputs must match."""
    data, p7 = read(checked.CONFIG), list(map(json.loads, path.read_text().splitlines()))
    report = p7[0]["report"]
    config = data["configuration"]
    target = read(checked.common.branch.SOURCE)
    row = [r for r in p7 if r["event"] == "root" and r["role"] == "location"][-1]
    result = [r for r in p7 if r["event"] == "resolved" and r["points"] == [row["parameters"]]]
    require(len(result) == 1 and len(row["temperature"]) == 33 and row["native"]["converged"]
            and row["native"]["status"] == row["native"]["iterations"] == 0 and row["margin"] > 1.
            and result[0]["diagnostics"]["all_chunk_coefficients_verified"]
            and result[0]["diagnostics"]["chunk_count"] == 84, "Missing measured P7 inputs")
    state = row["native"]
    t, p = map(np.array, (row["temperature"], row["parameters"]))
    obs = read(OBSERVED)["observation"]
    base = checked.anchor("a")
    require(pin(OBSERVED)["sha256"] == read(checked.ARCHIVE)["archive"][str(OBSERVED.relative_to(ROOT))]
            and report["observation_sha256"] == obs["sha256"] == read(checked.ARCHIVE)["observation"]
            and report["sigma"] == obs["uncertainty"] and report["internal_flux"] == base.saved["internal_flux_cgs"]
            and all(config[k] == report[k] for k in ("prior_lower", "prior_upper")), "Mismatched inputs")
    centers = data["domains"]["chemistry_pressure_bar"]
    boundaries = config["column"]["pressure_boundaries_bar"]
    case = dict(name="p7_grid", initial_temperature_K=None, pressure_boundaries_bar=boundaries, settings={})
    require(len(centers) == len(boundaries) == len(t) and centers[-1] == boundaries[-1]
            and np.array_equal(t, state["temperature"]+[state["bottom_temperature"]]), "Changed pressure or state")
    target.update(variant_case=case, factor=1, pressure_nodes_bar=centers, fixed_parameters=p.tolist())
    fingerprint = checked.common.corrected.fingerprint(target, read(checked.common.MODEL))
    require(fingerprint != base.saved["model_fingerprint"], "The reference is a different physical point")
    identity = {k: base.saved[k] for k in ("inputs", "physical_binding", "internal_flux_cgs", "provenance",
                                          "temperature_range_K")}
    identity.update(model_fingerprint=fingerprint, pressure_nodes_bar=centers, variant_case=case)
    descriptor = dict(source=pin(path), audit=pin(audit))
    sources = [*base.inputs, *descriptor.values(), report["manifest"], *map(pin, FILES)]
    inputs = checked.setup.unique_inputs(sources)
    return SimpleNamespace(branch="p7", layers=32, descriptor=descriptor, saved=identity, target=target,
        x=np.log(t), t=t, p=p, q=np.asarray(row["q"]), mask=np.asarray(state["convective_mask"]),
        jac=np.asarray(row["jacobian"])[:, :len(t)], forcing=np.asarray(row["jacobian"])[:, len(t):],
        config=config, inputs=inputs, prediction=np.array(result[0]["prediction"][0]),
        j7=np.array(result[0]["response"][0]), dt7=np.array(row["temperature_response"]),
        sigma=np.asarray(obs["uncertainty"]), observed=np.asarray(obs["observed"]))


def anchor():
    report = read(CONTROL)
    paths = [ROOT / k for k in report["archive"] if k.endswith(".jsonl") and "candidate_" in k]
    require(report["proposed_start_checked"] and all(report["repeated_controls"])
            and len(paths) == 1, "Missing candidate preflight")
    for name, digest in report["archive"].items():
        verify(dict(path=str(ROOT / name), sha256=digest))
    a = reference(paths[0], CONTROL)
    require(report["candidate"] == a.p.tolist(), "Different starting parameters")
    return a


def request(a):
    return dict(branch=a.branch, layers=32, inputs=a.inputs, parameters=a.p.tolist(),
                initial=a.descriptor, model=a.saved["model_fingerprint"]["sha256"],
                direction=grid.DIRECTION.tolist(), widths=list(dense.STEPS), hmc_ready=False)


def load(path):
    a = anchor()
    require(read(path) == request(a), "Stale comparison")
    return a


def correct(a, x, p, evaluate, engine, checkpoint, row):
    """Use secant corrections to the old derivative only for initial convergence."""
    row.update(parameters=p.tolist(), path=[])
    matrix, mask = a.jac.copy(), a.mask.copy()
    for i in range(32):
        t = np.exp(x)
        q = evaluate(x, p)
        if i:
            du = x-previous
            if du@du > 0.:
                matrix += np.outer(q-last-matrix@du, du)/(du@du)
        step, mask = dense.branch.active_step(q, matrix, mask)
        error = float(max(abs(t*step)))
        ok = bool(error <= 2.e-8 and np.array_equal(engine.candidate_mask(q), mask)
                  and engine.state_metrics(x, q, a.t, a.saved["temperature_range_K"])["strict_candidate"])
        row["path"].append(dict(x=x.tolist(), q=q.tolist(), mask=mask.tolist(), error_K=error, converged=ok))
        checkpoint(f"correct_{row['index']}_{i}_{error:.3g}")
        if ok:
            row.update(temperature_K=t.tolist(), mask=mask.tolist())
            return
        previous, last = x, q
        x = x+step/max(1., np.max(abs(step))/.04)
    raise ValueError("No certified matched-grid equilibrium")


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
                and column.entropy.entropy_scale == 1.e4 and column.pressure.size == 32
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


def controls(a, path=None):
    """Check the solver on a prescribed change to the archived temperature."""
    engine = checked.common.corrected.load_physics().engine
    t = a.t + 2.*np.cos(np.arange(a.t.size))
    x = np.log(t)
    q = a.q.copy()
    q[:len(t)][np.r_[True, ~a.mask]] = 0.
    q[len(t):][a.mask] = 0.
    matrix = a.jac*(1.+.01*np.sin(np.arange(t.size)))
    def evaluate(y, p):
        return q+matrix@(y-x)+a.forcing@(p-a.p)

    row = dict(index=0)
    correct(a, a.x, a.p, evaluate, engine, lambda _: None, row)
    error = float(np.max(abs(t-row["temperature_K"])))
    require(error < 1.e-7 and np.array_equal(a.mask, row["mask"]), "Changed affine reference")
    active = grid.joint.active
    u, b = (active(q, a.mask, v) for v in (matrix, a.forcing))
    expected = -np.linalg.solve(u, b)
    dx, history = grid.joint.response.implicit(t, active(q, a.mask, a.jac), b, lambda v, j: u@v+b[:, j])
    difference = float(np.max(abs(t[:, None]*(dx-expected))/(.005+.005*abs(t[:, None]*expected))))
    require(difference < .001, "Changed synthetic response")
    inputs = a.inputs if path is None else checked.setup.unique_inputs([*a.inputs, pin(path)])
    return dict(controls_passed=True, inputs=inputs, steps=len(row["path"]), error_K=error,
                normalized_response_error=difference, actions=len(history),
                scope="Shifted affine check only. Requires a fresh three-group physical evaluation.")


def audit(source):
    saved = read(source)
    a = load(verify(saved["request"]))
    result = grid.audit(source)
    require(saved["shared_execution_restored"], "Unrestored independent flux binding")
    result["shared_flux_checks"] = blocks.validate(saved)
    c = saved["points"][0]
    error = float(np.max(abs(np.asarray(saved["fixed_temperature"])-c["path"][0]["q"])))
    require(error == saved["anchor_replay_error"] and np.array_equal(saved["p7_residual"], a.q)
            and saved["changed_interfaces"] == (1+np.flatnonzero(a.mask != c["mask"])).tolist()
            and saved["pressure_nodes_bar"] == a.saved["pressure_nodes_bar"]
            and saved["model_fingerprint"]["descriptor"]["base_model"]["descriptor"]["parameters"] == a.p.tolist(),
            "Changed reference state or corrected physical identity")
    return result


def run(args, report, save):
    original = dense.protocol.independent_fluxes
    with patch.object(dense.protocol, "independent_fluxes", blocks.reuse(original)):
        grid.run(args, report, save)
    report["shared_execution_restored"] = dense.protocol.independent_fluxes is original


@contextmanager
def configured():
    """Reuse the audited root and spectrum protocol with the declared comparison inputs."""
    with patch.multiple(grid, correct=correct, load=load, FILES=FILES, SCHEMA=SCHEMA, RESPONSE=RESPONSE), \
            patch.object(checked, "prepared", prepared):
        yield


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("request", "controls", "run", "audit-root", "spectrum", "audit-spectrum"),
                        required=True)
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
            grid.execute(args, SCHEMA, run, FILES)
        elif args.mode == "spectrum":
            grid.execute(args, RESPONSE, grid.spectrum, FILES)
        else:
            if args.mode == "request":
                result = request(anchor())
            elif args.mode == "controls":
                result = controls(load(args.request), args.request)
            else:
                result = dict((audit if args.mode == "audit-root" else grid.audit_spectrum)(args.source),
                              status="complete", hmc_ready=False)
            with args.output.open("x") as stream:
                print(json.dumps(result, indent=2, allow_nan=False), file=stream)
