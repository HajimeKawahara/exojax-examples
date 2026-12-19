"""Restart the 122-layer candidate from a certified coarser P8 profile.

Preserve the original P7 anchor and repeat its residual first. Only the
initial guess and the first temperature matrix change. The nonlinear,
implicit, independent flux and spectral checks remain in force.
"""

import argparse
from contextlib import contextmanager
import gc
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import continue_rce_p8_corrections_2026_12_15 as series
from continue_rce_p8_corrections_2026_12_15 import ROOT, old, pin, read, require, trial, verify


N = 122
TAG, CONFIGURED, PREPARED = series.tag, series.configured, trial.prepared
COARSE = "results/rce_p8_"+TAG(62)+"_p7_root"
STOP = "results/rce_p8_"+TAG(N)
FILES = [*series.FILES, __file__, *[ROOT/(COARSE+s+".json") for s in ("", "_audit")],
         *[ROOT/(STOP+s+".json") for s in ("_p7_root", "_status", "_plan")]]


def tag(n):
    return TAG(n)+("_transfer" if n == N else "")


def transfer(a):
    source = ROOT/(COARSE+".json")
    coarse, proof = read(source), read(ROOT/(COARSE+"_audit.json"))
    require(proof["root_verified"] and proof["evidence_audit_passed"] and pin(source) in proof["inputs"]
            and coarse["comparison"] == proof["comparison"] and coarse["comparison"]["passed"]
            and coarse["fixed_parameters"] == a.p.tolist() and coarse["layers"] == 62 and a.layers == N
            and coarse["model_fingerprint"] == a.saved["model_fingerprint"], "Missing paired coarse column")
    center = coarse["points"][0]
    t = np.array(center["temperature_K"])
    p, target = [np.log(c["pressure_nodes_bar"]) for c in (coarse, a.saved)]
    require(t.shape == p.shape == (63,) and target.shape == (123,)
            and np.all(np.diff(p) > 0.) and np.all(np.diff(target) > 0.)
            and np.array_equal(p[[0,-1]], target[[0,-1]])
            and np.array_equal(t, np.exp(center["path"][-1]["x"]))
            and center["native_state"]["converged"], "Different pressure interval or state")
    return np.log(np.interp(target, p, t))


def stopped():
    status, root = [read(ROOT/(STOP+s+".json")) for s in ("_status", "_p7_root")]
    plan = read(verify(status["plan"]))
    require(status["status"] == root["status"] == "failed" and status["active_stage"] == "p7_root"
            and not status["completed_stages"] and root["error"] == "ValueError: Cycling linearized active set"
            and root["request"] == plan["requests"]["p7"] and root["layers"] == N
            and len(root["points"]) == 1 and len(root["points"][0]["path"]) == 4, "Different failure")
    for file in plan["inputs"]:
        verify(file)
    return root


@contextmanager
def prepared(a, args, report, save):
    import jax
    with PREPARED(a, args, report, save) as phys:
        x = transfer(a)
        require(report["fixed_temperature"] == stopped()["fixed_temperature"], "Different first residual")
        gc.collect()
        jax.clear_caches()
        engine = phys.physics.engine
        matrix_fn, directional = engine.split.prepare(phys.column, phys.context, a.p, phys.views,
                engine.thermal.factored.prepare_local_jacobian, engine.thermal.directional.prepare)
        primal, matrix, locality = matrix_fn(x, check_locality=True)
        a.transfer = dict(x=x.tolist(), q=primal.tolist(), matrix=matrix.tolist())
        report.update(transfer=a.transfer, transfer_locality=locality)
        phys.checkpoint("transfer_matrix")
        del matrix_fn, directional
        gc.collect()
        jax.clear_caches()
        yield phys


def correct(a, x, p, evaluate, engine, checkpoint, row):
    """Keep the fresh matrix separate from the implicit derivative."""
    if row["index"] == 0:
        require(np.array_equal(x, a.x) and np.array_equal(p, a.p), "Wrong anchor")
        anchor = dict(x=x.tolist(), q=evaluate(x, p).tolist())
        record = a.transfer if hasattr(a, "transfer") else read(ROOT/("results/rce_p8_"+tag(N)+"_p7_root.json"))["transfer"]
        x = transfer(a)
        a.jac = np.asarray(record["matrix"])
        require(np.array_equal(x, record["x"]) and a.jac.shape == (2*len(x)-1, len(x))
                and np.isfinite(a.jac).all() and anchor["q"] == stopped()["fixed_temperature"], "Wrong transfer")
        checkpoint("anchor_replay")
    series.SOLVE(a, x, p, evaluate, engine, checkpoint, row, limit=3*(N+1))
    if row["index"] == 0:
        require(np.max(abs(np.array(row["path"][0]["q"])-record["q"])) < .001, "Different seed primal")
        row["path"].insert(0, anchor)


@contextmanager
def configured(n, physical=None, prepare=False):
    if n != N:
        with CONFIGURED(n, physical):
            yield
        return
    if physical:
        require(pin(physical)["sha256"] == stopped()["request"]["sha256"], "Changed physical request")
    with patch.multiple(old, correct=series.SOLVE if prepare else correct, tag=tag, LIMIT=3*(N+1),
                        __file__=__file__, FILES=FILES), patch.object(trial, "prepared", prepared):
        yield


def evaluate(n, prepare=False, *, extended):
    if n != N:
        return series.evaluate(n, prepare, extended=extended)
    a = trial.anchor(n)
    transfer(a)
    require(read(verify(stopped()["request"])) == trial.request(a), "Changed pressure inputs")
    with configured(n, prepare=prepare):
        return series.ORIGINAL(n, prepare, extended=[n])


def main(args):
    if args.mode in ("prepare", "review", "profiles", "fits"):
        with patch.object(old, "evaluate", evaluate):
            return old.main(args)
    launch = args.mode == "run"
    require(read(args.request if launch else args.source)["layers"] == N, "Wrong driver")
    with configured(N, args.request if launch else None):
        return old.main(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "run", "audit-root", "spectrum",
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
