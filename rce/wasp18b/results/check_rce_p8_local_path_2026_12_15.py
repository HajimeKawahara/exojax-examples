"""Use a single measured P8 linearization for the local numerical path.

At every new position evaluate the original P7 profile twice as a control.
Then start the nonlinear iteration from the same fixed affine predictor.
Every derivative and spectrum used by the trajectory is measured afresh.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import check_rce_p8_candidate_path_2026_12_15 as path
import check_rce_p8_extended_energy_2026_12_15 as hot
import continue_rce_p8_corrections_2026_12_15 as extended
import restart_rce_p8_pressure_2026_12_15 as restarted
from check_rce_p8_candidate_path_2026_12_15 import ROOT, grid, matched, pin, read, require, verify


N = hot.energy.LAYERS
ENERGY = hot.energy.STUDY/"candidate_energy.json"
DENSE = ROOT/(hot.energy.PREFIX+"_a.json")
FILES = [*path.FILES, extended.__file__, restarted.__file__, path.__file__, hot.__file__, __file__, ENERGY, DENSE]
ORIGINAL = path.configured


def linearization(a):
    """Check the central matrix against its independent audit and response."""
    proof, dense = read(ENERGY), read(DENSE)
    require(a.layers == dense["layers"] == proof["layers"] == N and proof["evidence_audit_passed"]
            and proof["checks"]["action_scaled"] <= 1. and max(proof["checks"]["response_scaled"]) <= 1.
            and dense["status"] == "complete" and np.array_equal(dense["fixed_parameters"], a.reference)
            and dense["pressure_nodes_bar"] == a.saved["pressure_nodes_bar"], "Unpaired dense solution")
    for entry in (pin(DENSE), pin(hot.BASE), dense["temperature_matrix"], dense["measurements"]):
        require(proof["archive"][str(verify(entry).relative_to(ROOT))] == entry["sha256"], "Changed predictor")
    with np.load(verify(dense["temperature_matrix"])) as u, np.load(verify(dense["measurements"])) as v:
        x, j, dx, mask = u["log_temperature"], u["jacobian"], v["log_temperature_response"], v["mask"]
        require(np.array_equal(u["parameters"], a.reference) and np.array_equal(mask, a.mask)
                and np.array_equal(x, read(hot.BASE)["points"][0]["path"][-1]["x"])
                and np.array_equal(np.exp(x)[:, None]*dx, v["temperature_response"]), "Different predictor")
        return x, j, dx


def correct(a, x, p, evaluate, engine, checkpoint, row):
    if row["index"] == 0:
        require(np.array_equal(x, a.x) and np.array_equal(p, a.p), "Changed initial point")
        q = evaluate(x, p)
        center, a.jac, dx = linearization(a)
        predicted = center + dx@(p-a.reference)
        anchor = dict(x=x.tolist(), q=q.tolist(), predictor=predicted.tolist())
        checkpoint("anchor_check")
        x = predicted
    extended.correct(a, x, p, evaluate, engine, checkpoint, row)
    if row["index"] == 0:
        row["path"].insert(0, anchor)


@contextmanager
def configured(spectral=False):
    with ORIGINAL(spectral), patch.multiple(grid, FILES=FILES, correct=correct), \
            patch.object(grid.joint.response, "implicit", extended.implicit):
        yield


def evaluate(n):
    require(n == N, "Expected the measured candidate grid")
    a, state, evidence, archive = restarted.evaluate(N, extended=[N])
    proof = read(ENERGY)
    for key, digest in proof["archive"].items():
        require(archive.setdefault(key, digest) == digest, "Conflicting source")
        verify(dict(path=str(ROOT/key), sha256=digest))
    center, _, _ = linearization(SimpleNamespace(**dict(vars(a), reference=a.p)))
    require(np.array_equal(np.exp(center), state[0]) and proof["model"] == evidence["after_equilibration"]["model"],
            "Independent dense calculation uses a different equilibrium")
    return a, state, evidence, archive


def advance(count, prepare):
    with patch.multiple(path, FILES=FILES, __file__=__file__, configured=configured), \
            patch.object(path.pressure, "evaluate", evaluate):
        return path.advance(N, count, prepare)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "run", "audit-root", "spectrum", "audit-spectrum", "review"),
                        required=True)
    parser.add_argument("--layers", type=int, choices=[N], default=N)
    parser.add_argument("--count", type=int, choices=range(5))
    parser.add_argument("--branch", choices=("p7",))
    for name in ("request", "source", "audit", "output", "stop-file"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--max-seconds", type=float, default=10800)
    args = parser.parse_args()
    if args.mode == "prepare":
        print(advance(args.count, True))
    elif args.mode == "review":
        result = advance(args.count, False)
        with args.output.open("x") as out:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=out)
        print(result["tree"])
    else:
        with configured(args.mode == "spectrum"):
            if args.mode == "run":
                grid.execute(args, grid.SCHEMA, matched.run, FILES)
            elif args.mode == "spectrum":
                grid.execute(args, grid.RESPONSE, grid.spectrum, FILES)
            else:
                audit = matched.audit if args.mode == "audit-root" else grid.audit_spectrum
                proof = audit(args.source)
                with args.output.open("x") as out:
                    print(json.dumps(dict(proof, status="complete", hmc_ready=False),
                                     indent=2, allow_nan=False), file=out)
