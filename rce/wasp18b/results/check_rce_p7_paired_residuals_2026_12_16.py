"""Check both evaluations of the residual before handing a root to the native solver."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import check_rce_p7_common_prior_2026_12_15 as prior
from check_rce_p7_common_prior_2026_12_15 import ROOT, bounded, fresh, job, pin, require

SOLVE = bounded.solve
STEP = fresh.step


def agreement(q, other):
    delta = abs(np.asarray(q)-other)
    require(delta.shape == (65,) and np.max(delta[:33]) <= .001 and np.max(delta[33:]) <= 1.e-8,
            "Residual implementations disagree")


def solve(seed, p, forward, native, internal, checkpoint):
    """Use the original matrix and cap if the value-only flux needs another step."""
    retries = {}
    step = -1
    final = None

    def paired(x, q, j, mask):
        nonlocal step, final
        step += 1
        y, first = STEP(x, q, j, mask)
        if first["done"]:
            other, _ = forward(x, p, derivative=False)
            agreement(q, other)
            z, second = STEP(x, other, j, mask)
            require(np.array_equal(first["mask"], second["mask"]), "Different final interfaces")
            if not second["done"]:
                checkpoint(f"paired {step} {first['error_K']:.9g} {second['error_K']:.9g} K")
                retries[str(step)] = q
                return z, second
            final = other
        return y, first

    with patch.object(fresh, "step", paired):
        result = SOLVE(seed, p, forward, native, internal, checkpoint)
    require(np.array_equal(final, result["verification"]["q"]), "Changed value-only residual")
    return dict(result, paired=dict(source=pin(__file__), retries=retries))


def replay(root):
    """The ordinary audit has already reconstructed each update and the final certificate."""
    path = root["path"]
    agreement(path[-1]["q"], np.array(root["verification"]["q"]))
    if "paired" not in root:
        return []
    paired = root["paired"]
    require(paired["source"] == pin(__file__), "Different paired check")
    changes = []
    for key, q in paired["retries"].items():
        i = int(key)
        require(str(i) == key and 0 <= i < len(path)-1, "Invalid retry index")
        actual = path[i]
        agreement(q, np.array(actual["q"]))
        mask = np.array(path[i-1]["mask"]) if i else np.zeros(32, bool)
        _, initial = STEP(np.array(actual["x"]), np.array(q), np.array(actual["jacobian"]), mask)
        require(initial["done"] and not actual["done"] and initial["mask"].tolist() == actual["mask"],
                "Unnecessary retry or mask change")
        changes.append(dict(index=root["index"], step=root["step"], iteration=i,
                            derivative_K=initial["error_K"], direct_K=actual["error_K"],
                            final_K=path[-1]["error_K"], verified_K=root["verification"]["error_K"]))
    return changes


def interruption():
    source = ROOT/"results/rce_p7_common_prior_2026_12_15_0.jsonl"
    log = source.with_suffix(".log")
    rows = bounded.READ(source)
    with prior.policy():
        config, anchors, files = prior.bank.inputs()
        design = [v for group in prior.bank.GROUPS[0] for v in
                  prior.bank.points(config["configuration"], [(i, anchors[i]) for i in group])]
        roots = [r for r in rows if r["event"] == "root"]
        report = rows[0]["report"]
        require(report["inputs"] == files and report["scope"] == prior.SCOPE and report["part"] == 0 and
                rows[-1]["event"] == "failed" and rows[-1]["error"] == "Extra correction during certification"
                and len(roots) == len(design)-1 == 14, "Different prior interruption")
        for r, (i, h, _, p) in zip(roots, design[:-1], strict=True):
            require((r["index"], r["step"]) == (i, h), "Changed prior order")
            prior.root(r, p, None, report["internal_flux"])
            replay(r)
        i, h, _, p = design[-1]
    trace = [v.split()[1:] for v in log.read_text().split("Traceback (")[0].splitlines()[-7:]]
    require([v[0] for v in trace] == ["solve", "newton", "newton", "iterate", "iterate", "native", "sensitivity"]
            and (int(trace[0][1]), float(trace[0][2])) == (i, h) and i == 3 and "ValueError: "+rows[-1]["error"]
            in log.read_text(), "Changed stop trace")
    updates = [float(v[2]) for v in trace[1:5]]
    require(updates[1] <= 2.e-8 < updates[2] and updates[3] <= 2.e-8, "Different stopping conditions")
    archive = {str(Path(f["path"]).relative_to(ROOT)): f["sha256"] for f in
               [*files, pin(source), pin(log), pin(__file__)]}
    return dict(schema="exojax.paired-stop/1", archive=archive, earlier_roots=len(roots), index=i,
                parameters=p.tolist(), rounded_updates_K=updates, error=rows[-1]["error"])


def analyze(paths):
    result = prior.analyze(paths)
    proof = prior.STUDY/"prior_stop.json"
    require(interruption() == prior.read(proof), "Different earlier certificate")
    result["archive"][str(proof.relative_to(ROOT))] = pin(proof)["sha256"]
    implementation = pin(__file__)
    result["archive"][str(Path(__file__).resolve().relative_to(ROOT))] = implementation["sha256"]
    retries, stops = [], []
    with prior.policy():
        for part, path in enumerate(paths):
            roots = [r for r in bounded.READ(path) if r["event"] == "root"]
            amended = ["paired" in r for r in roots]
            require(all(amended) or not any(amended), "Mixed implementations in one run")
            retries.extend(c for r in roots for c in replay(r))
            earlier = ROOT/f"results/rce_p7_common_prior_2026_12_15_{part}.jsonl"
            if not earlier.exists() or path.resolve() == earlier:
                continue
            rows = bounded.READ(earlier)
            old = [r for r in rows if r["event"] == "root"]
            require(all(amended) and rows[-1]["event"] == "failed" and
                    rows[-1]["error"] == "Extra correction during certification" and len(old) < len(roots),
                    "Wrong interruption")
            for left, right in zip(old, roots[:len(old)], strict=True):
                require(left["parameters"] == right["parameters"] and
                        bounded.candidate.comparison(left, right, exact=False)["passed"], "Different earlier root")
            state = roots[len(old)]
            stops.append(dict(part=part, earlier_roots=len(old), error=rows[-1]["error"],
                              index=state["index"], step=state["step"], repeated=bool(state["paired"]["retries"])))
            result["archive"][str(earlier.relative_to(ROOT))] = pin(earlier)["sha256"]
    require(stops and stops[0]["part"] == 0 and stops[0]["index"] == 3, "Missing stopped prior check")
    return dict(result, paired_retries=retries, earlier_stops=stops)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("stop")
    run = modes.add_parser("run")
    run.add_argument("part", type=int, choices=range(len(prior.bank.GROUPS)))
    run.add_argument("path", type=Path)
    review = modes.add_parser("review")
    review.add_argument("paths", type=Path, nargs="+")
    review.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "stop":
        report = interruption()
        with (prior.STUDY/"prior_stop.json").open("x") as stream:
            print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), file=stream)
        print(report["parameters"], report["rounded_updates_K"])
    elif args.mode == "run":
        with patch.object(bounded, "solve", solve):
            prior.measure(args.part, args.path)
    else:
        data = analyze(args.paths)
        if args.output:
            require(data["full_design"], "Incomplete paired check")
            with args.output.open("x") as stream:
                print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False), file=stream)
        print(data["all_matched"], data["paired_retries"], data["earlier_stops"])
