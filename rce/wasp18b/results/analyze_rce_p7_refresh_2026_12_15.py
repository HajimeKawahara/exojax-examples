"""Audit the failed chord, its fresh-matrix retry and all repeated spectra."""

import argparse
import json
from pathlib import Path

import numpy as np

import check_rce_p7_refresh_2026_12_15 as retry
from check_rce_p7_refresh_2026_12_15 import ROOT, first, job, pin, require, run, verify

audit = first.audit
energy = audit.controls.energy


def active_matrix(j, mask):
    n = len(mask)+1
    rows = np.r_[0, np.where(mask, np.arange(n, 2*n-1), np.arange(1, n))]
    return np.asarray(j)[rows, :n]


def radius(original, physical, mask):
    """Spectral radius of the old chord iteration in this local active set."""
    a, u = (active_matrix(m, np.asarray(mask)) for m in (original, physical))
    return float(max(abs(np.linalg.eigvals(np.eye(len(a))-np.linalg.solve(a, u)))))


def failure(record, seed, p, internal):
    require(record["event"] == "reproduced" and record["error"] == retry.ERROR
            and record["prior"] == [pin(retry.OLD), pin(retry.LOG)] and len(record["attempts"]) == 7,
            "Wrong interruption")
    trials = iter(record["attempts"])
    steps = []

    def measure(x, point, *, derivative):
        item = next(trials)
        require(np.array_equal(x, item["x"]) and np.array_equal(p, point)
                and derivative == item["derivative"], "Changed failed step")
        if "q" in item:
            return np.array(item["q"]), None
        raise ValueError(retry.ERROR)

    try:
        job.solve(seed, p, measure, None, internal, steps.append)
    except ValueError as exc:
        require(str(exc) == retry.ERROR and next(trials, None) is None and len(steps) == 6, "Different stall")
    else:
        raise ValueError("No failure")
    log = [r.split(" ", 1)[1] for r in retry.LOG.read_text().splitlines() if " iterate " in r and r[0].isdigit()]
    require(log[-6:] == steps, "Did not match all six printed corrections")
    t = np.exp(record["attempts"][-1]["x"])
    outside = np.flatnonzero((t < 1500.) | (t > 4500.))
    require(outside.size > 0, "Expected an invalid temperature proposal")
    return dict(parameters=p.tolist(), original_seed=11, steps=steps, proposed_range_K=[min(t), max(t)],
                outside_rows=outside.tolist(), error=retry.ERROR, physical_exclusion=False)


def audit_steps(rows, p, seed):
    steps = iter(rows)
    replayed = []

    def measure(x, point, *, derivative):
        step = next(steps)
        require(derivative and np.array_equal(x, step["x"]) and np.array_equal(p, point)
                and np.all((1500. <= np.exp(x)) & (np.exp(x) <= 4500.)), "Changed Newton inputs")
        return np.array(step["q"]), np.array(step["jacobian"])

    for i, step in enumerate(retry.fresh(seed, p, measure, replayed.append)):
        require(job.serializable(step) == rows[i], "Modified Newton update")
    require(next(steps, None) is None and step["done"] and len(replayed) == len(rows), "Incomplete correction")
    return replayed


def review(path, *, partial=False):
    old = retry.original()
    raw = first.rows(path)
    require(raw[:18] == old[:-1], "Changed earlier measurements")
    meta, data, anchors, files, previous = run.inputs()
    original, _, _ = run.bank.inputs()
    y, s = map(np.array, (data["observed"], data["uncertainty"]))
    model = raw[0]["report"]
    require(raw[0]["initialization"] == first.rule() and model["inputs"] == files
            and model["gas_binding_restored"] and all(model[k] == meta[k] for k in
                ("runtime", "manifest", "sigma", "parameters", "internal_flux", "prior_lower",
                 "prior_upper", "observation_sha256")), "Changed inputs")
    internal = model["internal_flux"]
    archive = {}
    for item in [*map(pin, [__file__, path, retry.__file__, first.__file__, first.BOUNDARY, audit.__file__,
                    audit.controls.audit.__file__, audit.controls.__file__, *energy.FILES]), *files, meta["manifest"]]:
        name = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(name, item["sha256"]) == item["sha256"], "Changed source")
    before = first.rows(first.INITIAL)
    repeats = [all(before[i][k] == raw[i][k] for k in ("points", "prediction", "response", "diagnostics"))
               and all(before[i-1][k] == raw[i-1][k] for k in ("temperature", "temperature_response"))
               for i in (4, 7)]
    require(all(repeats), "Earlier proposals did not repeat")
    seeds, bank, states = {}, {}, []
    for i, ref in ((0, 2), (11, 17)):
        x, u, mask = run.bank.seed(anchors[i])
        row, state = raw[ref], anchors[i]["state"]
        q, j = map(np.asarray, (row["q"], row["matrix"]))
        require(row["event"] == "anchor" and row["index"] == i and
                np.max(abs(q[:33]+internal-state["radiative_flux"])) <= .001
                and np.max(abs(q[33:]-state["stability_residual"])) <= 1.e-8, "Different anchor")
        seeds[i] = x, u, q, j, mask

    def checked(row, point, i, role):
        require(row["index"] == i and row["role"] == role, "Wrong physical assignment")
        item = audit.controls.audit.root(row, point, seeds[i], internal)
        item.update(seed=i, role=role, energy=energy.rates(row, original))
        states.append(item)
        return row

    chi = [float(np.sum(((previous[1]-y)/s)**2))]
    for stage, pos in enumerate((1, 5, 8, 11)):
        if stage < 3:
            point = first.location(meta, data, previous)
            points = point[None, :]
        else:
            points = run.stencil(point)
        request = raw[pos]
        require(request["event"] == "batch" and request["stage"] == stage
                and np.array_equal(request["points"], points)
                and np.all((points > meta["prior_lower"]) & (points < meta["prior_upper"])), "Different probe")
        start = pos+1+int(stage == 0)
        block = [dict(checked(raw[start+j], p, 0, "location" if stage < 3 else "probe"))
                 for j, p in enumerate(points)]
        record = raw[start+len(points)]
        require(record["event"] == "resolved" and np.array_equal(record["points"], points), "Missing response")
        run.pilot.accept(points, record["prediction"], record["response"], record["diagnostics"], bank)
        for row, p in zip(block, points):
            row.update(zip(("prediction", "response"), bank[tuple(p)]))
        if stage < 3:
            center = block[0]
            previous = point, *bank[tuple(point)]
            chi.append(float(np.sum(((previous[1]-y)/s)**2)))
    require(len(bank) == 7 and np.array_equal(point, first.read(first.BOUNDARY)["proposal"]["candidate"]),
            "Unexpected initialization")
    stencils = audit.differences(center, block, y, s)
    rows = iter(raw[18:])
    for i in (11, 0):
        check = next(rows)
        require(check["event"] == "rechecked" and check["index"] == i and
                all(np.array_equal(check[k], val) for k, val in zip(("q", "matrix"), seeds[i][2:4])),
                "Different initial derivative")
    lost = failure(next(rows), seeds[11], point, internal)
    path_records = [r["step"] for r in raw if r["event"] == "newton"]
    for step in path_records:
        item = next(rows)
        require(item["event"] == "newton" and item["step"] == step, "Reordered Newton path")
    if path_records:
        lost["linearized_chord_radius"] = radius(seeds[11][3], path_records[0]["jacobian"], path_records[0]["mask"])
    result = dict(candidate=point.tolist(), original_failure=lost, stencils=stencils, chi_square=chi,
                  initialization=first.rule(), repeated_controls=repeats, newton_steps=len(path_records))
    if partial and (not path_records or not path_records[-1]["done"] or len(raw) < 23+len(path_records)):
        return result
    updates = audit_steps(path_records, point, seeds[11])
    other = checked(next(rows), point, 11, "alternative")
    require(other["path"][:-1] == path_records and len(other["path"]) == len(path_records)+1,
            "Different Newton certificate")
    exact = checked(next(rows), point, 0, "repeat")
    alternative = audit.comparison(other, center, exact=False)
    repeat = audit.comparison(exact, center, exact=True)
    result.update(alternative=alternative, repeat=repeat, steps=updates,
                  final_chord_radius=radius(seeds[11][3], other["jacobian"], other["native"]["convective_mask"]))
    if partial:
        return result
    d = next(rows)
    replay = {}
    require(d["event"] == "repeat_spectra" and np.array_equal(d["points"], list(bank)), "Different spectral order")
    run.pilot.accept(d["points"], d["prediction"], d["response"], d["diagnostics"], replay)
    df, dj = (max(float(np.max(abs((replay[k][j]-v[j]).T/s))) for k, v in bank.items()) for j in (0, 1))
    require(max(df, dj) < 1.e-8, "Changed physical response on second reading")
    end = next(rows)
    report = end["report"]
    require(next(rows, None) is None and end["event"] == "complete" and report["inputs"] == files
            and not end["hmc_ready"] and end["initialization"] == first.rule()
            and report["retry"] == pin(retry.__file__) and report["coefficient_compatibility"]["reads"] == 84*8
            and all(report[k] == model[k] for k in ("runtime", "manifest", "sigma", "prior_lower", "prior_upper",
                                                     "parameters", "observation_sha256", "internal_flux"))
            and all(report[k]["restored"] for k in ("execution_adapter", "merged_continuation_execution",
                "diffgrid_compatibility", "coefficient_compatibility")), "Unverified recovery")
    u, singular, _ = np.linalg.svd(center["response"]/s[:, None], full_matrices=False)
    summary = energy.summarize([r["energy"] for r in states])
    success = (alternative["passed"] and repeat["passed"] and all(v["passed"] for v in stencils)
               and not summary["unstable"] and chi[-1] < chi[0] and singular[-1] > 0.)
    return dict(result, schema="exojax.p7-start/2", archive=archive, states=states, linear_energy=summary,
                projected_residual=float(np.linalg.norm(u.T@((y-center["prediction"])/s))),
                singular_values=singular.tolist(), proposed_start_checked=bool(success),
                spectral_replay=dict(profiles=len(replay), chunks=84, coefficient_reads=672,
                                     maximum_difference_sigma=df, maximum_derivative_per_sigma=dj),
                scope="P7 initialization and replay. This trial leaves physical branch weights open.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    record = review(args.source.resolve(), partial=args.output is None)
    if args.output:
        with args.output.open("x") as out:
            print(json.dumps(record, indent=2, allow_nan=False), file=out)
    print(record["newton_steps"], record["original_failure"])
    print(record.get("alternative"), record.get("repeat"), record.get("proposed_start_checked"))
