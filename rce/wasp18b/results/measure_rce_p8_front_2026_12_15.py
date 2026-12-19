"""Attempt a displaced C482 front at the original composition and irradiation."""

import argparse
import json
from pathlib import Path

import numpy as np

import measure_rce_p8_turn_2026_12_15 as arc
from _rce_wasp18b_p8_check import execute
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, require


front = arc.dense.load(ROOT / "tools/rce/front.py", "rce_front")
FILES = [*arc.FILES, __file__, front.__file__]
SCHEMA = "exojax.p8-front-trial/1"
INDEX = 170


def design():
    a, seed, jac = arc.system()
    p = np.asarray(a.saved["pressure_nodes_bar"])
    with np.load(arc.FILES[-1]) as z:
        t = np.exp(z["log_temperature"])
    require(np.argmin(np.diff(t)) == 168 and np.argmin(np.diff(a.t)) == 175, "Changed C482 fronts")
    trial, matrix = front.interpolate(p, (t, jac), (a.t, a.jac), INDEX)
    return a, seed, trial, matrix


def controls():
    """Compare the two preconditioners on a known linearized B system."""
    a, seed, trial, matrix = design()
    _, _, jac = arc.system()
    with np.load(arc.FILES[-1]) as z:
        t = np.exp(z["log_temperature"])
    n = len(t)
    idx = np.arange(n)
    w = np.clip((65-abs(idx-176))/50, 0., 1.)
    _, shifted = front.translate(t, jac, 7, w*w*(3-2*w))
    moved = shifted * a.t
    rows = np.r_[0, np.where(a.mask, np.arange(n, 2*n-1), np.arange(1, n))]
    records = []
    for local in (False, True):
        if local:
            moved[:, 176] = a.jac[:, 176]
        e = np.linalg.solve(moved[rows], a.jac[rows]-moved[rows])
        radius = float(np.max(abs(np.linalg.eigvals(e))))
        initial = a.t + .35*np.sin(idx*.312) + 2.*np.exp(-np.square((idx-176)/3))
        path = []

        def accept(x, q, mask):
            return (np.array_equal(mask, a.mask) and np.max(abs(q[rows[rows < n]])) < .005
                    and np.max(abs(q[rows[rows >= n]])) < 5.e-10)

        result, _ = front.correct(initial, moved, a.mask, 176, lambda x: a.q + a.jac@(x-a.x),
                                  arc.dense.branch.active_step, accept, path.append)
        records.append(dict(use_measured_column=local, chord_radius=radius, evaluations=len(path),
                            first_step_K=path[0]["error_K"], error_K=float(np.max(abs(result-a.t)))))
    require(records[0]["chord_radius"] > 1 > records[1]["chord_radius"]
            and max(r["error_K"] for r in records) < 2.e-7 and np.isfinite(matrix).all()
            and np.argmin(np.diff(trial)) == INDEX-1, "Failed linear controls")
    return dict(controls_passed=True, inputs=arc.checked.setup.unique_inputs(list(map(pin, FILES))),
        scope="Measured B linearization. A front at index 170 remains an untested physical candidate.",
        linear_controls=records, initial_temperature_K=float(trial[INDEX]))


def trace(a, seed, trial, matrix, evaluate, engine, report, checkpoint):
    row = dict(index=0, path=[], parameters=a.p.tolist())
    report.update(points=[row], trial_temperature_K=trial.tolist())

    def step(entry):
        row["path"].append(entry)
        checkpoint(f"step_{len(row['path'])}_{entry['error_K']:.4g}")

    t, mask = front.correct(trial, matrix, seed[-1], INDEX, evaluate, arc.dense.branch.active_step,
                            arc.accepted(engine, seed, a), step)
    row.update(temperature_K=t.tolist(), mask=mask.tolist())


def comparison(a, seed, report, fluxes):
    r = report["points"][0]
    t, mask = np.asarray(r["temperature_K"]), np.asarray(r["mask"])
    errors = arc.flux_errors(report, fluxes)
    node = int(1+np.argmin(np.diff(t)))
    return dict(root_verified=bool(node == INDEX and max(errors) <= .1), independent_flux_errors_cgs=errors,
                node=node, pressure_bar=a.saved["pressure_nodes_bar"][node], temperature_K=float(t[node]),
                maximum_shift_K=float(np.max(abs(t-report["trial_temperature_K"]))),
                separation_from_failed_A_K=float(np.max(abs(t-np.exp(seed[0])))),
                separation_from_B_K=float(np.max(abs(t-a.t))),
                active_interfaces=(np.flatnonzero(mask)+1).tolist(), historical_branch_identity_verified=False)


def run(args, report, save):
    a, seed, trial, matrix = design()
    with arc.checked.prepared(a, args, report, save) as phys:
        report.update(branch="front170", grid_reference="b", seed=pin(arc.A), fixed_parameters=a.p.tolist(),
            scope="Same C482 atmosphere and parameters. Intermediate front identity only.")
        trace(a, seed, trial, matrix, lambda x: phys.evaluate(x, a.p), phys.physics.engine, report, phys.checkpoint)
        fluxes = arc.certify(phys, args, report)
        report["comparison"] = comparison(a, seed, report, fluxes)


def audit(path):
    saved = read(path)
    a, seed, trial, matrix = design()
    require(saved["schema_version"] == SCHEMA and saved["branch"] == "front170" and saved["grid_reference"] == "b"
            and saved["seed"] == pin(arc.A) and np.array_equal(saved["fixed_parameters"], a.p)
            and len(saved["points"]) == 1, "Changed fixed parameters or trial design")
    engine, fluxes = arc.physical_audit(a, saved, FILES)
    row = saved["points"][0]
    steps = iter(row["path"])
    rebuilt = {}
    trace(a, seed, trial, matrix, lambda _: np.asarray(next(steps)["q"]), engine, rebuilt, lambda _: None)
    require(np.array_equal(trial, saved["trial_temperature_K"]) and next(steps, None) is None
            and all(row[k] == v for k, v in rebuilt["points"][0].items()), "Altered front correction")
    result = comparison(a, seed, saved, fluxes)
    require(saved["comparison"] == result, "Altered comparison")
    return dict(evidence_audit_passed=True, inputs=[pin(path), *map(pin, FILES)],
                root_verified=result["root_verified"], comparison=result, branch="front170")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("controls", "run", "audit"), required=True)
    parser.add_argument("--branch", choices=("a",))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--max-seconds", type=float, default=7200)
    args = parser.parse_args()
    if args.mode == "run":
        execute(args, SCHEMA, run, FILES)
    else:
        result = controls() if args.mode == "controls" else audit(args.source)
        with args.output.open("x") as stream:
            json.dump(dict(result, status="complete", hmc_ready=False), stream, indent=2, allow_nan=False)
            stream.write("\n")
