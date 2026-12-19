"""Continue a measured secant path with an iteration limit scaled to the column.

Use the same request, initial temperatures, equilibrium equations and tests.
Rebuild the matrix by replaying the stored residuals. Remeasure both ends of
the prefix before accepting any new iterate. All four probes start afresh.
"""

import argparse
from contextlib import contextmanager
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import extend_rce_p8_corrections_2026_12_15 as old
from extend_rce_p8_corrections_2026_12_15 import ROOT, implicit, pin, read, require, trial, verify


FIRST = 62
ORIGINAL, TAG, SOLVE = old.evaluate, old.tag, old.correct
BASE = ROOT/("results/rce_p8_"+TAG(FIRST))
STATUS, STOP = [Path(str(BASE)+s) for s in ("_status.json", "_p7_root.json")]
PREFIX = old.LIMIT
FILES = [*old.FILES, __file__]
correct = SOLVE


def tag(n):
    return TAG(n)+("_continued" if n >= FIRST else "")


def stopped():
    status = read(STATUS)
    plan = read(verify(status["plan"]))
    source = read(STOP)
    require(status["status"] == source["status"] == "failed" and status["active_stage"] == "p7_root"
            and source["layers"] == FIRST and not status["completed_stages"]
            and source["error"] == "ValueError: No certified matched-grid equilibrium"
            and plan["requests"]["p7"] == source["request"], "Different budget stop")
    for item in plan["inputs"]:
        verify(item)
    center, = source["points"]
    require(len(center["path"]) == PREFIX and not any(t["converged"] for t in center["path"])
            and source["fixed_temperature"] == center["path"][0]["q"], "Invalid prefix")
    return source, [STATUS, STOP, verify(status["plan"]), *[verify(f) for f in plan["inputs"]]]


def resume(solver, center, a, x, p, evaluate, engine, checkpoint, row):
    if row["index"]:
        return solver(a, x, p, evaluate, engine, checkpoint, row)
    history = center["path"]
    require(np.array_equal(p, center["parameters"]), "Different starting parameters")

    def residual(y, params):
        i = len(row["path"])
        if i >= PREFIX:
            return evaluate(y, params)
        record = history[i]
        require(np.array_equal(y, record["x"]) and np.array_equal(params, p), "Changed secant request")
        q = np.array(record["q"])
        if i in (0, PREFIX-1):
            require(np.array_equal(evaluate(y, params), q), "Changed physical residual")
        return q

    solver(a, x, p, residual, engine, checkpoint, row)
    require(row["path"][:PREFIX] == history, "Different secant sequence")


@contextmanager
def configured(n, physical=None):
    limit = 3*(n+1)
    solver = partial(SOLVE, limit=limit)
    files = FILES
    if n == FIRST:
        source, inputs = stopped()
        files = list(dict.fromkeys([*FILES, *inputs]))
        if physical:
            require(pin(physical)["sha256"] == source["request"]["sha256"], "Different input")
            solver = partial(resume, solver, source["points"][0])
    with patch.multiple(old, correct=solver, LIMIT=limit, tag=tag, __file__=__file__, FILES=files):
        yield


def evaluate(n, prepare=False, *, extended):
    if n < FIRST:
        return ORIGINAL(n, prepare, extended=extended)
    with configured(n):
        result = ORIGINAL(n, prepare, extended=[n])
    if not prepare and n == FIRST:
        root = read(ROOT/("results/rce_p8_"+tag(n)+"_p7_root.json"))
        source = read(STOP)
        require(root["request"]["sha256"] == source["request"]["sha256"]
                and root["points"][0]["path"][:PREFIX] == source["points"][0]["path"],
                "Unverified initial corrections")
    return result


def main(args):
    if args.mode == "inspect":
        source, files = stopped()
        a = trial.anchor(FIRST)
        require(read(verify(source["request"])) == trial.request(a), "Different pressure experiment")
        engine = trial.checked.common.corrected.load_physics().engine
        records = source["points"][0]["path"]
        trace = iter(records)
        point = dict(index=0)
        try:
            SOLVE(a, a.x, a.p, lambda *_: np.array(next(trace)["q"]), engine, lambda _: None, point)
        except ValueError as error:
            require(str(error) == "No certified matched-grid equilibrium" and point == source["points"][0]
                    and next(trace, None) is None, "Changed prefix")
        else:
            raise ValueError("Unexpected equilibrium")
        pins = [pin(f) for f in [*files, *FILES]]
        return dict(schema="exojax.secant-prefix/1", layers=FIRST, prefix=PREFIX,
                    archive={str(verify(q).relative_to(ROOT)):q["sha256"] for q in pins},
                    steps_K=[t["error_K"] for t in records],
                    flux_cgs=[float(max(abs(np.array(t["q"])[:FIRST+1][np.r_[True, ~np.array(t["mask"])]])))
                              for t in records], prefix_verified=True, root_verified=False)
    if args.mode in ("prepare", "review", "profiles", "fits"):
        with patch.object(old, "evaluate", evaluate):
            return old.main(args)
    launch = args.mode == "run"
    n = read(args.request if launch else args.source)["layers"]
    require(n >= FIRST, "Use the original driver on smaller grids")
    with configured(n, args.request if launch else None):
        return old.main(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("inspect", "prepare", "run", "audit-root", "spectrum",
                        "audit-spectrum", "review", "profiles", "fits"), required=True)
    parser.add_argument("--layers", type=int, nargs="+", choices=trial.LAYERS)
    parser.add_argument("--extended", type=int, nargs="+", choices=trial.LAYERS, default=[32])
    parser.add_argument("--branch", choices=("p7",))
    for name in ("request", "source", "audit", "output", "stop-file"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--max-seconds", type=float, default=10800)
    args = parser.parse_args()
    report = main(args)
    if report is not None:
        if args.output:
            with args.output.open("x") as stream:
                print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=stream)
        print(report.get("schema"), report.get("all_responses_verified"), report.get("completed_grids"))
