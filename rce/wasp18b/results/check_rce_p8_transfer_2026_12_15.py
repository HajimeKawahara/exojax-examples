"""Replay the four recorded steps before a linearized active set cycled."""

import argparse
import json
from pathlib import Path

import numpy as np

from restart_rce_p8_pressure_2026_12_15 import (
    FILES, N, ROOT, STOP, pin, read, require, series, stopped, transfer, trial, verify,
)


def review():
    source = stopped()
    a = trial.anchor(N)
    require(read(verify(source["request"])) == trial.request(a), "Different requested atmosphere")
    center, = source["points"]
    trace = iter(center["path"])
    engine = trial.checked.common.corrected.load_physics().engine
    row = dict(index=0)

    def replay(x, p):
        item = next(trace)
        require(np.array_equal(p, a.p) and np.array_equal(x, item["x"]), "Different secant position")
        return np.asarray(item["q"])

    try:
        series.SOLVE(a, a.x, a.p, replay, engine, lambda _: None, row, limit=len(center["path"]))
    except ValueError as error:
        require(str(error) == "No certified matched-grid equilibrium" and row == center
                and next(trace, None) is None and source["fixed_temperature"] == center["path"][0]["q"],
                "Changed correction sequence")
    else:
        raise ValueError("Unexpected convergence")
    target = transfer(a)
    history = [dict(peak_update_K=r["error_K"], active=(1+np.flatnonzero(r["mask"])).tolist(),
                 maximum_flux_cgs=float(np.max(abs(np.asarray(r["q"])[:N+1]))),
                 peak_displacement_K=float(np.max(abs(np.exp(r["x"])-a.t)))) for r in row["path"]]
    plan = read(ROOT/(STOP+"_plan.json"))
    archive = {}
    for item in [*map(pin, [*FILES, __file__]), *plan["inputs"]]:
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Conflicting files")
    return dict(schema="exojax.p8-temperature-transfer/1", archive=archive, parameters=a.p.tolist(),
                layers=N, reason=source["error"], history=history, verified_prefix=True,
                transferred_K=np.exp(target).tolist(), maximum_initial_change_K=float(max(abs(np.exp(target)-a.t))),
                scope="Only the four saved steps can be replayed. The failure is recorded by the physical driver.",
                root_verified=False, cycle_reproduced=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    result = review()
    with parser.parse_args().output.open("x") as file:
        print(json.dumps(result, allow_nan=False, sort_keys=True, indent=2), file=file)
    print(result["history"], result["maximum_initial_change_K"])
