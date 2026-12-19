"""Repeat the P7 injection and all six fits with one bounded initialization rule."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import scipy

import analyze_rce_p7_pilot_2026_12_15 as audit
import check_rce_p7_common_prior_2026_12_15 as common
from check_rce_p7_common_prior_2026_12_15 import ROOT, STUDY, bank, comparison, job, pin, read, require, verify


trial = bank.pilot
carry = audit.continuation
SCOPE = "P7 synthetic fits with interpolated starting temperatures, bounded Newton corrections and independent errors."
REFERENCE = STUDY/"recovery.json"


def batch(settings, measured):
    points, fits = job.fit_round(settings, measured)
    require(len(points) == len(set(map(tuple, points))) and all(tuple(p) not in measured for p in points),
            "Duplicate request")
    return fits, {tuple(p): [] for p in points}


@contextmanager
def experiment():
    # Use the existing streamed measurement and checkpoint routines. There are no sampler chains here.
    meta, _, files = trial.experiment()
    with common.policy():
        files.extend([*bank.inputs()[2], *map(pin, (__file__, common.__file__, REFERENCE, carry.__file__,
                                                   audit.__file__, *audit.energy.FILES))])
        settings = {k: meta[k] for k in ("parameters", "prior_lower", "prior_upper", "sigma")}
        settings.update(scipy=scipy.__version__, scope=SCOPE)
        original = trial.run

        def run(record, checkpoint):
            def emit(event, **fields):
                if "report" in fields:
                    fields["report"]["scope"] = SCOPE
                record(event, **fields)

            original(emit, checkpoint)

        with patch.multiple(trial, experiment=lambda: (meta, settings, files), batch=batch, run=run), \
                patch.object(audit, "analyze", review):
            yield settings


def review(source, partial=False):
    meta, settings, files = trial.experiment()
    data = carry.read_rows(source)
    initial = data[0]
    report = initial["report"]
    archive = {}
    for item in [*files, pin(source), report["manifest"], *carry.lineage(initial, data)]:
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Conflicting source")
    require(initial["event"] == "model" and report["inputs"] == files and initial["settings"] == settings
            and report["gas_binding_restored"] and report["chemical_retry"] == pin(trial.gas.CONTROL)
            and report["scope"] == SCOPE and all(report[k] == meta[k] for k in ("manifest", "runtime", "sigma",
                "parameters", "prior_lower", "prior_upper", "observation_sha256", "internal_flux")), "Changed setup")
    seed = tuple(map(np.asarray, (initial["x"], report["parameters"], initial["q"], initial["matrix"], initial["mask"])))
    nominal = read(job.setup.NOMINAL)["evaluations"][0]
    internal = report["internal_flux"]
    require(report["control"] == job.control(SimpleNamespace(internal_flux=internal), nominal, seed), "Changed anchor")
    model = read(job.setup.SAVED)
    measured, states = {}, []
    rows = iter(data[1:])
    while True:
        points, fits = job.fit_round(report, measured)
        row = next(rows, None)
        if row is None and partial and measured:
            return dict(spectra=len(measured), pending=len(points))
        if not points:
            break
        require(row and row["event"] == "batch" and row["size"] == len(measured) and row["replay"] == fits
                and row["chains"] == [[] for p in points] and np.array_equal(row["points"], points), "Changed fit")
        for point in points:
            current = next(rows)
            state = common.root(current, point, seed, internal)
            states.append(dict(state, energy=audit.energy.rates(current, model)))
        response = next(rows)
        require(response["event"] == "resolved" and np.array_equal(response["points"], points), "Missing response")
        trial.accept(points, response["prediction"], response["response"], response["diagnostics"], measured)
    require(row and row["event"] == "complete" and next(rows, None) is None and row["runs"] == fits
            and len(measured) == len(states) == row["evaluations"] and row["report"]["inputs"] == files
            and row["report"]["scope"] == SCOPE and not row["hmc_ready"] and all(row["report"][k]["restored"]
                for k in ("execution_adapter", "merged_continuation_execution", "diffgrid_compatibility",
                          "coefficient_compatibility")), "Incomplete recovery")
    proof = read(REFERENCE)
    previous, original_roots = {}, {}
    for name in ("", "_centered"):
        path = f"results/rce_p7_recovery_2026_12_15{name}.jsonl"
        archive[path] = proof["archive"][path]
        old_rows = carry.read_rows(verify(dict(path=ROOT/path, sha256=archive[path])))
        previous.update(comparison.samples(old_rows))
        original_roots.update({tuple(r["parameters"]): r for r in old_rows if r["event"] == "root"})
    common_points = comparison.compare(previous, measured, np.asarray(report["sigma"]))
    pairs = [common.bounded.candidate.comparison(r, original_roots[tuple(r["parameters"])], exact=False)
             for r in data if r["event"] == "root" and tuple(r["parameters"]) in previous]
    require(proof["passed"] and len(previous) == 37 and common_points["common"] == len(pairs) >= 4,
            "Missing reference")
    shifts = []
    widths = np.asarray(report["prior_upper"])-report["prior_lower"]
    for fit, old in zip(fits, proof["results"], strict=True):
        require(fit["noise"] == old["noise"] and len(fit["runs"]) == 3, "Different injection")
        for r, prior in zip(fit["runs"], old["runs"], strict=True):
            require(r["initial"] == prior["initial"], "Changed initial parameters")
            if r.get("passed"):
                shifts.append(float(max(abs(np.asarray(r["parameters"])-prior["parameters"])/widths)))
            del r["points"]
        del fit["observed"]
    passed = (all(f["passed"] for f in fits) and len(shifts) == 6 and max(shifts) < .001
              and common_points["passed"] and all(p["passed"] for p in pairs))
    return dict(schema="exojax.p7-grid-recovery/1", scope=SCOPE, archive=archive, results=fits, states=states,
                linear_energy=audit.energy.summarize([s["energy"] for s in states]), comparisons=common_points,
                paired_roots=pairs, parameter_changes=shifts, passed=passed, continuous_support_verified=False)


def measure(output, seconds):
    start = monotonic()

    def checkpoint(stage):
        print(round(monotonic()-start, 2), stage, flush=True)

    with output.open("x") as stream:
        def record(event, **fields):
            data = dict(event=event, elapsed_s=monotonic()-start, **fields)
            print(json.dumps(job.serializable(data), allow_nan=False), file=stream, flush=True)
            if event == "resolved" and monotonic()-start >= seconds:
                raise carry.Pause

        try:
            trial.run(record, checkpoint)
        except carry.Pause:
            checkpoint("budget stop after complete spectral batch")
        except Exception as error:
            record("failed", error=str(error))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "resume", "check", "review"))
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seconds", type=int, default=20500)
    args = parser.parse_args()
    require(0 < args.seconds <= 20500, "Invalid segment budget")
    with experiment() as design:
        if args.mode == "plan":
            print(list(batch(design, {})[1]))
        elif args.mode == "run":
            measure(args.source, args.seconds)
        elif args.mode == "resume":
            carry.resume("pilot", args.source, args.output, args.seconds)
        elif args.mode == "check":
            print(review(args.source, partial=True).get("spectra", "complete"))
        else:
            result = review(args.source)
            with args.output.open("x") as stream:
                print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=stream)
            print(result["passed"], len(result["states"]), result["parameter_changes"], result["comparisons"])
