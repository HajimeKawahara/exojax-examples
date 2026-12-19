"""Pair the replacement CKD tables with their own weights on the original grid.

The unchanged pressure grid returns the original column. The refined grids
already construct a new column using the installed opacity tables.
"""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import analyze_rce_p8_pressure_2026_12_15 as pressure
from analyze_rce_p8_pressure_2026_12_15 import ROOT, pin, read, require, trial, verify

ORIGINAL = pressure.evaluate
PREFIX = "results/rce_p8_" + pressure.tag(32)
TAG = pressure.tag(32) + "_ng64"
PROOF = ROOT/"mceg/studies/wasp18b/quadrature.json"
FILES = [*trial.FILES, __file__, PROOF]
ERROR = "weights must be one-dimensional with length Ng."


def diagnose():
    from exojax.opacity.ckd.mixing import mix_ckd_rorr
    from rce_wasp18b_validation import variant_column

    archive = {}

    def record(item):
        path = verify(item)
        archive[str(path.relative_to(ROOT))] = item["sha256"]
        return read(path)

    state = record(pin(ROOT/(PREFIX+"_status.json")))
    plan = record(state["plan"])
    stopped = record(pin(ROOT/(PREFIX+"_p7_root.json")))
    req = record(stopped["request"])
    a = trial.anchor(32)
    case = a.saved["variant_case"]
    require(state["status"] == stopped["status"] == "failed" and not state["completed_stages"]
            and state["active_stage"] == "p7_root" and stopped["points"] == [dict(index=0)]
            and stopped["stage"] == "prepare_views" and "fixed_temperature" not in stopped
            and stopped["error"] == "ValueError: "+ERROR and req == trial.request(a)
            and plan["requests"]["p7"] == stopped["request"] and case == stopped["variant_case"]
            and a.saved["model_fingerprint"] == stopped["model_fingerprint"], "Different failed attempt")
    meta = ROOT/"results/rce_wasp18b_final8_manifest.json"
    require(pin(meta) in stopped["inputs"], "Changed initial column")
    base = record(pin(meta))
    edges = np.asarray(base["column"]["pressure_boundaries_bar"])
    example = SimpleNamespace(pressure=np.sqrt(edges[1:]*edges[:-1]), boundaries=edges)
    require(variant_column(example, case) is example, "Column no longer reused")
    rows = record(record(plan["namespace_plan"])["mirror"])["files"]
    replacements = stopped["thermal_opacity_installation"]["replacements"]
    require(len(rows) == len(replacements) == 8, "Missing tables")
    rules = {}
    for entry, verified, binding in zip(rows, replacements, stopped["evaluation"]["tables"][:8], strict=True):
        name = entry["species"]
        require(name == verified["species"] == binding["species"] and binding["shape"] == [16, 32, 64, 5522]
                and entry["historical_path"] == verified["coefficients"]["path"]
                and entry["sha256"] == verified["coefficients"]["sha256"], "Changed quadrature table")
        for size, file in ((16, base["files"][base["opacity"]["ckd"][name]["asset"]]), (64, entry)):
            with open(file["path"], "rb") as raw:
                require(hashlib.file_digest(raw, "sha256").hexdigest() == file["sha256"], "Changed coefficients")
            with np.load(file["path"], allow_pickle=False) as table:
                w = table["weights"]
            require(w.shape == (size,) and np.all(w > 0.) and abs(sum(w)-1.) < 1.e-12
                    and np.array_equal(rules.setdefault(size, w), w), "Inconsistent weights")
    tau = np.linspace(.01, 1., 8*64).reshape(8, 1, 64, 1)
    try:
        mix_ckd_rorr(tau, rules[16])
    except ValueError as exc:
        require(str(exc) == ERROR, "Different rejection")
    else:
        raise ValueError("Stale weights accepted")
    example.g_weights = rules[16]
    example.ckd = {r["species"]: SimpleNamespace(ckd_info=SimpleNamespace(
        weights=rules[64], log_kggrid=SimpleNamespace(shape=tuple(r["shape"])))) for r in replacements}
    exact = dict(old=rules[16].tolist(), new=rules[64].tolist())
    with weights(example, exact):
        fresh = np.asarray(mix_ckd_rorr(tau, example.g_weights))
    delta = abs(float((fresh[0, :, 0]-tau[:, 0, :, 0].sum(axis=0)) @ rules[64]))
    require(fresh.shape == (1, 64, 1) and np.isfinite(fresh).all() and delta < 1.e-12
            and example.g_weights is rules[16], "Invalid corrected mixture")
    try:
        with weights(example, exact):
            raise RuntimeError("Restoration probe")
    except RuntimeError as exc:
        require(str(exc) == "Restoration probe" and example.g_weights is rules[16], "Unrestored weights")
    for f in [__file__, pressure.__file__, *trial.FILES, ROOT/"examples/rce_wasp18b_validation.py",
              ROOT/"examples/_rce_wasp18b.py", ROOT/"src/exojax/opacity/ckd/mixing.py",
              stopped["thermal_opacity_installation"]["driver"]["path"]]:
        archive[str(Path(f).resolve().relative_to(ROOT))] = pin(f)["sha256"]
    return dict(schema="exojax.ckd-weight-replay/1", archive=archive, **exact,
                mean_error=delta, inputs=stopped["request"], layers=32, species=len(rows),
                model=req["model"], error=ERROR, mixture_verified=True, original_root_verified=False)


@contextmanager
def weights(column, proof):
    """Use the checked table operand without changing the grid or the solver."""
    old = column.g_weights
    tables = [op.ckd_info for op in column.ckd.values()]
    require(column.pressure.shape == (32,) and old.shape == (16,) and np.array_equal(old, proof["old"])
            and len(tables) == 8 and len(proof["new"]) == 64
            and all(t.log_kggrid.shape == (16, 32, 64, 5522)
                    and np.array_equal(t.weights, proof["new"]) for t in tables), "Unexpected column")
    try:
        column.g_weights = tables[0].weights
        yield
    finally:
        column.g_weights = old


def run(args, report, save):
    corrected, proof = trial.checked.common.corrected, read(PROOF)
    original = corrected.prepared_physics
    require(read(args.request) == read(verify(proof["inputs"])) and proof["mixture_verified"], "Changed request")
    checks = []
    report["quadrature"] = checks

    @contextmanager
    def prepared(physics, *params):
        thermal = physics.engine.thermal
        load = thermal.prepared

        @contextmanager
        def bind(record):
            with load(record) as setup:
                base = setup[0]
                old = base.g_weights
                with weights(base, proof):
                    checks.append(dict(old=old.size, new=base.g_weights.size, species=len(base.ckd)))
                    yield setup
                checks[-1]["restored"] = base.g_weights is old

        with patch.object(thermal, "prepared", bind), original(physics, *params) as state:
            require(state[0].g_weights.shape == (64,) and np.array_equal(state[0].g_weights, proof["new"]),
                    "Mismatched physical column")
            yield state
        require(thermal.prepared is load, "Unrestored table reader")

    with patch.object(corrected, "prepared_physics", prepared):
        trial.matched.run(args, report, save)
    require(corrected.prepared_physics is original, "Unrestored physics")


def audit(path):
    root, proof = read(path), read(PROOF)
    require(root["quadrature"] == [dict(old=16, new=64, species=8, restored=True)]
            and read(verify(root["request"])) == read(verify(proof["inputs"]))
            and all(pin(f) in root["inputs"] for f in FILES), "Changed weight binding")
    result = trial.matched.audit(path)
    result["inputs"] = trial.checked.setup.unique_inputs([*result["inputs"], pin(__file__), pin(PROOF)])
    return result


def evaluate(n, prepare=False):
    if n != 32:
        return ORIGINAL(n, prepare)

    def controls(a, path):
        result = trial.matched.controls(a, path)
        require(read(path) == read(verify(read(PROOF)["inputs"])), "Different candidate")
        result["inputs"] = trial.checked.setup.unique_inputs([*result["inputs"], pin(__file__), pin(PROOF)])
        return result

    api = SimpleNamespace(**dict(vars(trial), __file__=__file__,
                          matched=SimpleNamespace(controls=controls, audit=audit)))
    with patch.multiple(pressure, trial=api, tag=lambda _: TAG):
        return ORIGINAL(n, prepare)


def main(args):
    if args.mode == "diagnose":
        return diagnose()
    if args.mode == "prepare":
        print(evaluate(32, True))
        return
    if args.mode in ("review", "profiles", "fits"):
        with patch.object(pressure, "evaluate", evaluate):
            if args.mode == "review":
                return pressure.review(args.layers)
            if args.mode == "profiles":
                import analyze_rce_p8_profile_increments_2026_12_15 as module
            else:
                import analyze_rce_p8_source_fits_2026_12_15 as module
            return module.analyze(args.layers, True)
    with trial.configured():
        if args.mode == "run":
            trial.grid.execute(args, trial.SCHEMA, run, FILES)
        elif args.mode == "spectrum":
            trial.grid.execute(args, trial.RESPONSE, trial.grid.spectrum, FILES)
        else:
            review = audit if args.mode == "audit-root" else trial.grid.audit_spectrum
            return dict(review(args.source), status="complete", hmc_ready=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("diagnose", "prepare", "run", "audit-root", "spectrum",
                        "audit-spectrum", "review", "profiles", "fits"), required=True)
    parser.add_argument("--layers", type=int, nargs="+", choices=trial.LAYERS)
    parser.add_argument("--branch", choices=("p7",))
    for name in ("request", "source", "audit", "output", "stop-file"):
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--max-seconds", type=float, default=10800)
    args = parser.parse_args()
    data = main(args)
    if data is not None:
        if args.output:
            with args.output.open("x") as out:
                print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False), file=out)
        print(data.get("schema"), data.get("all_responses_verified"), data.get("completed_grids"))
