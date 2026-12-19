"""Test the P7 initial and retained states from a second fixed atmospheric seed."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

import analyze_rce_p7_refresh_2026_12_15 as reviewed
from analyze_rce_p7_refresh_2026_12_15 import ROOT, audit, energy, first, job, pin, require, retry, run, verify


PILOT = ROOT/"results/rce_p7_conditional_2026_12_15.jsonl"
AUDIT = ROOT/"mceg/studies/wasp18b/conditional.json"


def controls(data):
    """Reuse only exact pilot positions, including a retained rejection."""
    gas = {tuple(row["parameters"]):row for row in data if row["event"] == "root"}
    bank = {}
    for r in data:
        if r["event"] == "resolved":
            run.pilot.accept(r["points"], r["prediction"], r["response"], r["diagnostics"], bank)
    require(gas.keys() == bank.keys(), "Unpaired root")
    requested = {}
    for chain, state in enumerate(data[-1]["runs"]):
        keys = [v for v in state["events"] if v["event"] in ("initial", "draw")]
        require([v["event"] for v in keys] == ["initial", "draw", "draw"], "Changed stopping rule")
        for v in keys:
            key = tuple(v["theta"])
            require(key in gas, "No exact response for the retained point")
            requested.setdefault(key, []).append([chain, v["index"]])
    require(len(data[-1]["runs"]) == 3 and 3 <= len(requested) <= 9, "Different pilot design")
    return [(np.asarray(p), gas[p], bank[p], hits) for p, hits in requested.items()]


def inputs():
    report = json.loads(AUDIT.read_text())
    files = list(map(pin, [__file__, AUDIT, PILOT, retry.__file__, reviewed.__file__, retry.OLD, retry.LOG]))
    require(report["candidate_data"] and report["numerical_replay_passed"]
            and report["archive"][str(PILOT.relative_to(ROOT))] == pin(PILOT)["sha256"], "Unverified pilot")
    for k, v in report["archive"].items():
        verify(dict(path=str(ROOT/k), sha256=v))
    data = first.rows(PILOT)
    meta, _, seeds, sources, _ = run.inputs()
    x, p, mask = run.bank.seed(seeds[11])
    row = retry.original()[17]
    seed = (x, p, np.array(row["q"]), np.array(row["matrix"]), mask)
    return meta, data[0]["settings"], controls(data), seed, files+sources


def measure(path):
    meta, settings, cases, seed, files = inputs()
    report = dict(inputs=files, anchor=11)
    start = monotonic()

    def checkpoint(stage):
        print(round(monotonic()-start, 2), stage, flush=True)
        require(monotonic()-start < 24000., "Repeat time budget")

    with path.open("x") as f:
        def save(event, **extra):
            row = dict(event=event, **extra)
            print(json.dumps(job.serializable(row), allow_nan=False), file=f, flush=True)

        with run.pilot.gas.opened(report, checkpoint) as (column, context, _):
            internal = float(column.internal_flux)
            report.update(internal_flux=internal)
            forward = job.blocks.prepare(column, context)
            native = job.host.host_solver(column.solver_arguments, dict(column.solver_options,
                max_iterations=1, max_active_set_iterations=1, valid_temperature=column.temperature_valid),
                context.bind(column.evaluate, column))
            keys = ("runtime", "sigma", "observation_sha256", "internal_flux", "manifest", "prior_lower",
                    "prior_upper", "parameters")
            require(all(job.serializable(report[k]) == meta[k] for k in keys), "Changed P7 model")
            q, j = forward(seed[0], seed[1], derivative=True)
            require(np.array_equal(q, seed[2]) and np.array_equal(j, seed[3]), "Changed predictor")
            save("anchor", q=q, matrix=j, report=report)
            roots = []
            for p, _, _, selected in cases:
                checkpoint(f"prepare {selected}")
                steps = list(retry.fresh(seed, p, forward, checkpoint))
                end = steps[-1]
                init = (end["x"], p, end["q"], end["jacobian"], end["mask"])
                row = job.solve(init, p, forward, native, internal, checkpoint)
                row["path"] = steps+row["path"]
                roots.append(row)
                save("root", selected=selected, **row)
            with job.model.accepted_coefficient_reader(column, report):
                points = np.array([r["parameters"] for r in roots])
                predict = run.pilot.controls.check.shared.prepare(column)
                a, b, d = predict(np.stack([r["temperature"] for r in roots]), points,
                    np.stack([r["temperature_response"] for r in roots]),
                    lambda i,n,s: checkpoint(f"repeat {i}/{n}") if i%10 == 0 or i in (1,n) else None)
                run.pilot.accept(points, a, b, d, {})
                save("resolved", points=points, prediction=a, response=b, diagnostics=d)
        save("complete", report=report)


def compare(p, physical, alternative, prior, spectrum, settings):
    result = audit.comparison(alternative, physical, exact=False)
    s, obs = (np.array(settings[k]) for k in ("sigma", "observed"))
    f, j = prior
    a, b = spectrum
    delta = (a-f)/s
    shift = np.linalg.norm((b-j)/s[:, None], axis=0)/np.maximum(1., np.linalg.norm(j/s[:, None], axis=0))
    grad = lambda y, g: (g/s[:, None]).T@((obs-y)/s)
    difference = grad(a, b)-grad(f, j)
    err = np.max(abs(difference)/(.005+.005*abs(grad(f, j))))
    same = result["passed"] and np.max(abs(delta)) < 1.e-6 and max(shift) < 1.e-4 and err < 1.
    return dict(result, parameters=p.tolist(), spectrum_sigma=float(max(abs(delta))), response=shift.tolist(),
                score_scaled=float(err), same_observation=bool(same))


def check(path):
    meta, settings, cases, seed, files = inputs()
    rows = iter(first.rows(path))
    control = next(rows)
    require(control["event"] == "anchor" and control["report"]["inputs"] == files
            and np.array_equal(control["q"], seed[2]) and np.array_equal(control["matrix"], seed[3]),
            "Wrong reference")
    model, _, _ = run.bank.inputs()
    selected = []
    for p, _, _, hits in cases:
        r = next(rows)
        require(r["event"] == "root" and r["selected"] == hits, "Wrong position")
        reviewed.audit_steps(r["path"][:-1], p, seed)
        result = audit.controls.audit.root(r, p, seed, meta["internal_flux"])
        selected.append((r, result))
    bank = {}
    batch = next(rows)
    require(batch["event"] == "resolved" and np.array_equal(batch["points"], [v[0] for v in cases]),
            "Wrong spectrum order")
    run.pilot.accept(batch["points"], batch["prediction"], batch["response"], batch["diagnostics"], bank)
    states = []
    for (row, check), (p, item, prior, hits) in zip(selected, cases, strict=True):
        states.append(dict(check, selected=hits, comparison=compare(p, item, row, prior, bank[tuple(p)], settings),
                           energy=energy.rates(row, model)))
    final = next(rows)
    report = final["report"]
    require(final["event"] == "complete" and next(rows, None) is None and report["inputs"] == files
            and report["anchor"] == 11 and report["coefficient_compatibility"]["reads"] == 672
            and all(report[k] == meta[k] for k in ("runtime", "sigma", "observation_sha256", "internal_flux",
                "manifest", "parameters", "prior_lower", "prior_upper"))
            and all(report[k]["restored"] for k in ("execution_adapter", "merged_continuation_execution",
                "diffgrid_compatibility", "coefficient_compatibility")), "Unverified final model")
    archive = json.loads(AUDIT.read_text())["archive"].copy()
    for f in [*files, pin(path), meta["manifest"]]:
        k = str(verify(f).relative_to(ROOT))
        require(archive.setdefault(k, f["sha256"]) == f["sha256"], "Conflicting source")
    return dict(schema="exojax.p7-retained/1", archive=archive, states=states,
                linear_energy=energy.summarize([s["energy"] for s in states]),
                same_at_selected=all(s["comparison"]["same_observation"] for s in states),
                scope="All initial and post-warmup selected states from the short conditional paths.",
                unique_solution_established=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "plan":
        print([p.tolist() for p, *_ in inputs()[2]])
    elif args.mode == "run":
        measure(args.path)
    else:
        result = check(args.path)
        if args.output:
            with args.output.open("x") as out:
                print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=out)
        print(len(result["states"]), result["same_at_selected"], result["linear_energy"]["unstable"])
