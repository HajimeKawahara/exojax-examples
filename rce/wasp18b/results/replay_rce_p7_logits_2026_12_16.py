"""Replay P7 NUTS trees with the C/O offset from the original logit.

The numerical status callback already receives the full unconstrained point.
Copy it during a single CPU replay. Compare the logit at every leaf to the
independent leapfrog calculation before checking the random selection.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np
import numpyro
from numpyro.infer import hmc_util
from scipy.special import expit

import logit_audit
import nuts
import pilot
import recovery
import replay_rce_p7_continuations_2026_12_15 as original
import selection
import trajectory_audit
from replay_rce_p8_requests_2026_12_15 import STUDY, digest, name, require, reviewed, sources


DYNAMICS = trajectory_audit.check
SELECT = selection.check
FILES = (__file__, original.__file__, pilot.__file__, recovery.__file__, logit_audit.__file__)


def record(plan, index, bank):
    """Copy the unconstrained coordinate already supplied to the numerical status callback."""
    values = []
    callback = nuts.io_callback

    def capture(report, result_type, z, *args, **kwargs):
        def observe(point, *fields):
            values.append(np.array(point))
            return report(point, *fields)
        return callback(observe, result_type, z, *args, **kwargs)

    with patch.object(nuts, "io_callback", capture):
        replay = pilot.advance(plan, bank, index)
    return replay, np.asarray(values)


def inspect(plan, index, run, bank):
    actual, z = record(plan, index, bank)
    require(actual == run and run["status"] == "complete", "Changed sampler trajectory")
    shifted, trace, pairs = logit_audit.offset_view(plan, run, bank, z)
    start = np.asarray(plan["starts"][index])
    logits = [np.log(start-plan["lower"])-np.log(plan["upper"]-start)]

    def observe(point):
        logits.append(point.copy())
        return expit(point)

    with patch.object(trajectory_audit, "expit", observe):
        trees = DYNAMICS(shifted, index, trace, pairs)
    require(np.shape(logits) == z.shape, "Missing dynamical states")
    error = float(np.max(abs(logits-z)))
    require(error <= 2.e-10, "Different unconstrained trajectory")
    choices = SELECT(shifted, index, trace, pairs)
    physical = np.array(run["visited"])[:, 1]-.2
    positive = physical > 0.
    inverse = np.log(physical[positive])-np.log1p(-physical[positive])
    info = dict(evaluations=len(z), minimum_logit=float(z[:, 1].min()),
                minimum_offset=float(np.min(np.array(trace["visited"])[:, 1])),
                rounded_to_lower=int(np.sum(~positive)), maximum_logit_error=error,
                inverse_error_above_limit=float(np.max(abs(inverse-z[positive, 1]))))
    return trees, choices, info


def check(case, data, proof):
    """Check the immutable inputs, each physical request and the stored audit."""
    require(jax.config.x64_enabled and jax.default_backend() == "cpu" and numpyro.__version__ == "0.19.0",
            "Use the original float64 CPU sampler")
    require(case == data["case"] and data["schema"] == "exojax.physical-replay/1"
            and proof["kernel_sha256"] == data["kernel_sha256"] == digest(hmc_util.__file__)
            and not any(data["settings"]["observed"]) and proof["numerical_replay_passed"]
            and proof["settings"] == {k: v for k, v in data["settings"].items() if k != "observed"},
            "Changed physical trial")
    plan = data["settings"]
    bank = {tuple(r["point"]): (np.array(r["residual"]), np.array(r["jacobian"])) for r in data["responses"]}
    require(len(bank) == len(data["responses"]) == proof["independent_states"]
            and [list(x) for x in bank] == [r["parameters"] for r in proof["states"]], "Wrong physical bank")
    require(len(plan["starts"]) == len(data["runs"]) == 3, "Incomplete streams")
    archive = {name(f): digest(f) for f in FILES}
    for f, expected in {**sources(), name(STUDY/(case+".json")): digest(STUDY/(case+".json"))}.items():
        require(data["archive"][f] == expected, "Changed recorded input")
        archive[f] = expected
    streams, visited = [], set()
    for i, run in enumerate(data["runs"]):
        trees, choices, info = inspect(plan, i, run, bank)
        for a, b in zip(trees, proof["trajectories"][i], strict=True):
            require(all(a[k] == b[k] for k in ("steps", "phase", "directions", "retained", "moved",
                        "step_size", "turned", "depth_limited", "acceptance")), "Different tree")
        reference = proof["selection"][i]
        require(choices["draws"] == reference["draws"], "Different number of comparisons")
        for a, b in zip(choices["checks"], reference["checks"], strict=True):
            require(all(a[k] == b[k] for k in ("retained", "moving", "excluded_subtree", "choices")),
                    "Different selection")
        streams.append(dict(info, minimum_margin=choices["minimum_margin"],
                            transitions=len(trees), reverse_error=max(t["reverse_error"] for t in trees)))
        visited.update(map(tuple, run["visited"]))
    require(visited == bank.keys(), "Unused measurement")
    return dict(schema="exojax.p7-logit-audit/1", archive=archive, case=case, streams=streams,
                positions=len(bank), transitions=sum(s["transitions"] for s in streams),
                exact_events=True, scope="P7 physical replay at the recorded positions only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("fixed_6", "fixed_8", "fixed_10"))
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    case = args.case
    path = STUDY/("requests_"+case+".json")
    proof = reviewed(STUDY/(case+".json"))
    if args.capture:
        require(case != "fixed_6", "Use the existing pilot")
        parent = "fixed_"+str(int(case.split("_")[1])-2)
        with patch.dict(original.PILOTS, {case: parent}):
            data = original.capture(case, args.capture, proof)
        earlier = reviewed(STUDY/("requests_"+parent+".json"))
        for k in ("lower", "upper", "observed", "sigma", "seeds", "starts", "inverse_mass", "step_size",
                  "target_accept", "warmup", "max_depth"):
            require(data["settings"][k] == earlier["settings"][k], "Changed physical target or proposal")
        require(data["responses"][:len(earlier["responses"])] == earlier["responses"], "Changed response prefix")
        for old, new in zip(earlier["runs"], data["runs"], strict=True):
            require(old["events"][:-1] == new["events"][:len(old["events"])-1]
                    and old["visited"] == new["visited"][:len(old["visited"])], "Changed trajectory prefix")
        data["archive"].update({name(f): digest(f) for f in FILES})
    else:
        data = reviewed(path)
    result = check(case, data, proof)
    if args.capture:
        with path.open("x") as out:
            print(json.dumps(dict(data, replay=result), sort_keys=True, allow_nan=False), file=out)
    elif case != "fixed_6":
        require(result == data["replay"], "Different logit replay")
    if args.output:
        result["archive"][name(path)] = digest(path)
        with args.output.open("x") as out:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=out)
    print(case, result["positions"], result["streams"])
