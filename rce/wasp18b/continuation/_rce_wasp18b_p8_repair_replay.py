"""Replay completed native calls and thermal seeds under checked P8 sources."""

from copy import deepcopy

import numpy as np

from diagnose_rce_wasp18b_p8_fallback import verify_historical_inputs
from diagnose_rce_wasp18b_p8_initialization import pin, read, require


SCHEMA = "exojax.p8-repaired-seed-overlap/1"
FIELDS = ("temperature", "bottom_temperature", "convective_mask")


def key(parameters, initial):
    values = [np.asarray(parameters), *[np.asarray(value) for value in initial]]
    return tuple((value.shape, value.dtype.str, tuple(value.reshape(-1).tolist())) for value in values)


class CheckedReplay:
    def __init__(self, paths, original, report):
        self.native, self.thermal, self.report = {}, {}, report
        expected = dict(original["solver_options"], max_residual_fallback=True)
        report.update(native_cache_hits=0, thermal_cache_hits=0)
        for path in paths:
            saved = read(path)
            require(saved["schema_version"] in (SCHEMA, "exojax.p8-seed-overlap/1", "exojax.p8-thermal-repair/1")
                    and saved["status"] in ("complete", "time_budget"), "Unexpected replay evidence")
            verify_historical_inputs(saved["inputs"])
            require(saved["execution_adapter"]["restored"] and saved["diffgrid_compatibility"]["restored"],
                    "Unrestored input adapter")
            require(saved["solver_options"] == expected and saved["maximum_stages"] == 6,
                    "Cached native options changed")
            if saved["schema_version"] == SCHEMA:
                require(saved["maximum_evaluations"] == 70 and saved["maximum_repair_phases"] == 2,
                        "Cached repair policy changed")
            report["inputs"].extend(saved["inputs"])
            source = pin(path)
            for point in saved["runs"]:
                parameters = point["parameters"]
                for attempt in point.get("attempts", [point]):
                    for stage in attempt.get("stages", []):
                        self.add_native(parameters, stage, source)
                    for repair in attempt.get("repairs", []):
                        for stage in repair["stages"]:
                            self.add_native(parameters, stage, source)
                        self.add_thermal(parameters, repair["source_state"], repair["thermal"], source)
                if saved["schema_version"] == "exojax.p8-thermal-repair/1":
                    require(saved["maximum_evaluations"] == 70, "Thermal budget changed")
                    require(pin(saved["source"]["path"]) == saved["source"], "Thermal source changed")
                    parent = read(saved["source"]["path"])
                    prior = next(row for row in parent["runs"] if row["name"] == saved["point"])
                    attempt = next(a for a in prior["attempts"] if a["seed_case"] == saved["seed"])
                    require(prior["parameters"] == parameters, "Thermal parameters changed")
                    self.add_thermal(parameters, attempt["state"], point["thermal"], source)

    def add_native(self, parameters, stage, source):
        state = stage["state"]
        if any(value is None or not np.all(np.isfinite(np.asarray(value, dtype=float)))
               for value in state.values()):
            return
        initial = (stage["initial_temperature_K"], stage["initial_bottom_temperature_K"],
                   stage["initial_convective_mask"])
        request = key(parameters, initial)
        require(request not in self.native or self.native[request]["state"] == state,
                "Conflicting identical native calls")
        self.native[request] = dict(state=deepcopy(state), source=source,
                                   seconds=stage.get("original_seconds", stage["seconds"]))

    def add_thermal(self, parameters, state, thermal, source):
        if "candidate_temperature_K" not in thermal:
            return
        require(thermal["parameters"] == list(parameters) and thermal["constrained"],
                "Thermal policy or parameters changed")
        require(np.array_equal(thermal["fixed_convective_mask"], state["convective_mask"]),
                "Thermal source mask changed")
        request = key(parameters, [state[field] for field in FIELDS])
        if request in self.thermal:
            previous = self.thermal[request]["thermal"]
            require(all(previous[field] == thermal[field] for field in
                        ("candidate_temperature_K", "candidate_convective_mask", "stop_reason")),
                    "Conflicting identical thermal calls")
        self.thermal[request] = dict(thermal=deepcopy(thermal), source=source)

    def wrap_native(self, solver):
        import jax
        import jax.numpy as jnp
        from exojax.atm.rce_device import DeviceRceResult
        from rce_wasp18b_validation import serializable

        native, run = solver.solve, solver.run
        replayed = None

        def solve(parameters, initial):
            nonlocal replayed
            request = key(parameters, initial)
            replayed = self.native.get(request)
            if replayed is not None:
                self.report["native_cache_hits"] += 1
                return DeviceRceResult(**{k: jnp.asarray(v) for k, v in replayed["state"].items()})
            state = jax.block_until_ready(native(parameters, initial))
            saved = serializable(state._asdict())
            if all(value is not None and np.all(np.isfinite(np.asarray(value, dtype=float)))
                   for value in saved.values()):
                self.native[request] = dict(state=saved, source=dict(kind="current_run"), seconds=None)
            return state

        def execute(parameters, on_stage=None):
            def observe(stage):
                if replayed is not None:
                    stage.update(replayed_from=replayed["source"], original_seconds=replayed["seconds"])
                if on_stage is not None:
                    on_stage(stage)
            return run(parameters, on_stage=observe)

        solver.solve, solver.run = solve, execute

    def wrap_thermal(self, solver):
        import jax.numpy as jnp
        from _rce_wasp18b_p8_thermal import ThermalSeed

        native = solver.run

        def execute(parameters, state, record, checkpoint, **options):
            require(options.get("max_evaluations", 70) == 70, "Thermal replay requires the original budget")
            request = key(parameters, [getattr(state, field) for field in FIELDS])
            previous = self.thermal.get(request)
            if previous is not None:
                record.update(deepcopy(previous["thermal"]), replayed_from=previous["source"])
                self.report["thermal_cache_hits"] += 1
                checkpoint()
                t = jnp.asarray(record["candidate_temperature_K"])
                return ThermalSeed((t[:-1], t[-1], jnp.asarray(record["candidate_convective_mask"])),
                    record["stop_reason"], len(record["evaluations"]), record["fixed_mask_root"])
            result = native(parameters, state, record, checkpoint, **options)
            self.add_thermal(np.asarray(parameters).tolist(), {field: getattr(state, field) for field in FIELDS},
                             record, dict(kind="current_run"))
            return result

        solver.run = execute
