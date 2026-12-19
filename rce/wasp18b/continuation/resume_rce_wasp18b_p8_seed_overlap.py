"""Resume a bounded seed check while retaining completed native solver calls.

Only identical parameter/initial-state requests can replay completed stages.
Continuation starts at the original seed and applies every original mask,
cycle, and budget test. Independent physical audits are recomputed. No state
is carried to a different parameter point, and unfinished calls are rerun.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np

import check_rce_wasp18b_p8_seed_overlap as driver
from _rce_wasp18b_p8_check import execute
from diagnose_rce_wasp18b_p8_fallback import verify_historical_inputs
from diagnose_rce_wasp18b_p8_initialization import ROOT, pin, read, require


def request_key(parameters, initial_state):
    return tuple(np.asarray(parameters).tolist()), tuple(
        tuple(np.asarray(value).reshape(-1).tolist()) for value in initial_state)


def completed_stages(saved):
    cache = {}
    for point in saved["runs"]:
        for attempt in point["attempts"]:
            for stage in attempt["stages"]:
                state = stage["state"]
                if any(value is None or not np.all(np.isfinite(np.asarray(value, dtype=float)))
                       for value in state.values()):
                    continue
                initial = (stage["initial_temperature_K"], stage["initial_bottom_temperature_K"],
                           stage["initial_convective_mask"])
                key = request_key(point["parameters"], initial)
                require(key not in cache or cache[key]["state"] == state,
                        "Identical native inputs returned different states")
                cache[key] = stage
    return cache


def run(args, report, save):
    saved = read(args.input)
    require(saved["schema_version"] == "exojax.p8-seed-overlap/1"
            and saved["status"] in ("complete", "time_budget"), "Unexpected seed-check input")
    verify_historical_inputs(saved["inputs"])
    require(saved["execution_adapter"]["restored"], "Input execution adapter not restored")
    cache = completed_stages(saved)
    known = {(entry["path"], entry["sha256"]) for entry in report["inputs"]}
    report["inputs"].extend(entry for entry in saved["inputs"]
                            if (entry["path"], entry["sha256"]) not in known)
    source = pin(args.input)
    report.update(resumed_from=source, replayed_stages=[],
                  replay_policy="Identical completed native calls; original continuation and physical audits rerun.")
    args.mode = saved["mode"]
    indices = [i for i, case in enumerate(saved["design"]) if case["name"] in saved["selected_cases"]]
    if args.start is None:
        args.start = min(indices)
    if args.stop is None:
        args.stop = max(indices) + 1
    original_prepared = driver.prepared

    @contextmanager
    def prepared(current_report):
        with original_prepared(current_report) as context:
            import jax.numpy as jnp
            import _rce_wasp18b_continuation as continuation
            from exojax.atm.rce_device import DeviceRceResult

            base = continuation.PreparedMaskContinuation

            class ReplayingContinuation(base):
                def __init__(self, *positional, **keywords):
                    super().__init__(*positional, **keywords)
                    native = self.solve

                    def solve(parameters, initial_state):
                        previous = cache.get(request_key(parameters, initial_state))
                        self.replayed = previous
                        if previous is None:
                            return native(parameters, initial_state)
                        return DeviceRceResult(**{key: jnp.asarray(value)
                                                  for key, value in previous["state"].items()})

                    self.solve = solve

                def run(self, parameters, on_stage=None):
                    def observe(stage):
                        if self.replayed is not None:
                            stage.update(replayed_from=source, original_seconds=self.replayed["seconds"])
                            current_report["replayed_stages"].append(dict(
                                parameters=np.asarray(parameters).tolist(), index=stage["index"]))
                        if on_stage is not None:
                            on_stage(stage)

                    return super().run(parameters, on_stage=observe)

            continuation.PreparedMaskContinuation = ReplayingContinuation
            try:
                yield context
            finally:
                continuation.PreparedMaskContinuation = base

    driver.prepared = prepared
    try:
        driver.run(args, report, save)
    finally:
        driver.prepared = original_prepared


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--max-seconds", type=float, default=1500)
    args = parser.parse_args()
    require(0 < args.max_seconds <= 1500, "Use a bounded GPU job")
    execute(args, "exojax.p8-seed-overlap/1", run,
            [__file__, ROOT / "continuation/check_rce_wasp18b_p8_seed_overlap.py", args.input])
