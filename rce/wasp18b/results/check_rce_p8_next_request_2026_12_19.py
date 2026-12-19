"""Verify the next unmeasured request of the two-turn P8 stream without starting a physical job."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

import continue_rce_p8_turning_path_2026_12_18 as path
import pilot
from replay_rce_p8_requests_2026_12_15 import STUDY, digest, name, require, reviewed

PROBE = STUDY/"next_request.json"


def next_request():
    counts = path.compact(False)
    bank = reviewed(path.REQUESTS)
    plan = dict(bank["settings"], draws=3)
    measured = {tuple(t["point"]): (np.array(t["residual"]), np.array(t["jacobian"])) for t in bank["responses"]}
    prior, = bank["runs"]
    state = pilot.advance(plan, measured, 0)
    require(state["status"] == "pending", "Unmeasured request expected")
    key = tuple(state["requested"])
    require(counts["positions"] == len(measured) == len(state["visited"])
            and counts["transitions"] == 2 and key not in measured
            and state["visited"] == prior["visited"] and state["events"] == prior["events"][:-1]
            and np.all(np.isfinite(key)) and np.all(np.array(plan["lower"]) < key)
            and np.all(key < np.array(plan["upper"])), "Wrong continuation point")
    # A point one representable float away in each coordinate cannot satisfy this request.
    near = np.nextafter(key, plan["upper"])
    wrong = dict(measured)
    wrong[tuple(near)] = measured[tuple(prior["events"][-2]["theta"])]
    require(tuple(near) != key and pilot.advance(plan, wrong, 0) == state, "Nearby measurement was reused")
    return state


def check(capture=False):
    state = next_request()
    guard = Path(__file__).with_name("retry_rce_p8_prestart_2026_12_18.py")
    files = (path.REPORT, path.REQUESTS, path.__file__, pilot.__file__, guard, __file__)
    result = dict(schema="exojax.p8-next-request/1", archive={name(f): digest(f) for f in files},
                  status=state["status"], requested=state["requested"], measured_positions=len(state["visited"]),
                  completed_draws=2, exact_prefix=True, nearby_ignored=True, new_measurements=0)
    if capture:
        import retry_rce_p8_prestart_2026_12_18 as stop

        proof = reviewed(path.REPORT)
        repeated = [int(s["tag"].removeprefix(path.PREFIX).split("_")[0]) for s in proof["stops"]]
        require(result["archive"][name(stop.__file__)] == proof["archive"][name(guard)], "Changed stop audit")
        with patch.object(stop.retry, "interrupted", stop.checked_stop):
            exact = path.advance("plan", proof["trees"][1]["steps"], repeated, draws=3)
        expected = dict(state, test="turning path", max_depth=proof["settings"]["max_depth"],
                        step_size=proof["settings"]["step_size"])
        require(exact == expected, "Raw and compact requests differ")
        path.save(PROBE, result)
    else:
        require(reviewed(PROBE) == result, "Changed request")
    return state["status"], state["requested"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true", help="Compare with the original physical archive")
    print(*check(parser.parse_args().capture))
