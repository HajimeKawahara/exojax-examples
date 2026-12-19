"""Replay the longer conditional P7 chains and verify their original prefixes."""

import argparse
import json
from pathlib import Path

import numpy as np
from replay_rce_p8_requests_2026_12_15 import (
    SOURCES, STUDY, digest, name, replay, require, reviewed, sources,
)

PILOTS = {"extended": "conditional", "fixed_6": "fixed"}


def capture(case, source, proof):
    require(proof["archive"].get(name(source)) == digest(source), "Unverified run")
    rows = list(map(json.loads, source.read_bytes().splitlines()))
    plan = rows[0]["settings"]
    sampler_ok = all(proof["archive"][name(m.__file__)] == digest(m.__file__) for m in SOURCES[:5])
    require(proof["prefix_identical"] and proof["candidate_data"] and proof["numerical_replay_passed"]
            and rows[-1]["event"] == "complete" and sampler_ok
            and {k: v for k, v in plan.items() if k != "observed"} == proof["settings"],
            "Different physical run or sampler")
    y = np.asarray(plan["observed"])
    require(y.shape == (121,) and np.isfinite(y).all(), "Missing observation")
    responses = [dict(point=p, residual=(f-y).tolist(), jacobian=j)
                 for r in rows if r["event"] == "resolved"
                 for p, f, j in zip(r["points"], r["prediction"], r["response"], strict=True)]
    require([x["point"] for x in responses] == [r["parameters"] for r in proof["states"]], "Different positions")
    files = [__file__, source, STUDY/(case+".json"), STUDY/("requests_"+PILOTS[case]+".json")]
    archive = {**sources(), **{name(p): digest(p) for p in files}}
    require(archive[name(source)] == proof["archive"][name(source)], "Physical run changed")
    return dict(schema="exojax.physical-replay/1", case=case, kernel_sha256=proof["kernel_sha256"],
                archive=archive,
                responses=responses, runs=rows[-1]["runs"], settings=dict(plan, observed=np.zeros_like(y).tolist()),
                scope="Exact replay including the original pilot. No new physical positions.")


def check(case, data, proof):
    pilot = reviewed(STUDY/("requests_"+PILOTS[case]+".json"))
    for path in (__file__, STUDY/(case+".json"), STUDY/("requests_"+PILOTS[case]+".json")):
        require(data["archive"][name(path)] == digest(path), "Changed continuation input")
    p, q = pilot["settings"], data["settings"]
    require(data["case"] == case and q["draws"] == 6 and p["draws"] < q["draws"]
            and all(p[k] == q[k] for k in p if k != "draws")
            and data["responses"][:len(pilot["responses"])] == pilot["responses"], "Changed physical prefix")
    for old, new in zip(pilot["runs"], data["runs"], strict=True):
        events = old["events"][:-1]
        require(old["events"][-1]["event"] == "complete" and new["events"][:len(events)] == events
                and new["visited"][:len(old["visited"])] == old["visited"], "Changed trajectory prefix")
    return replay(data, proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=PILOTS)
    parser.add_argument("--capture", type=Path, help="Create a new record from a reviewed complete physical run")
    args = parser.parse_args()
    path = STUDY/("requests_"+args.case+".json")
    proof = reviewed(STUDY/(args.case+".json"))
    data = capture(args.case, args.capture, proof) if args.capture else reviewed(path)
    result = check(args.case, data, proof)
    if args.capture:
        with path.open("x") as stream:
            print(json.dumps(dict(data, replay=result), sort_keys=True, allow_nan=False), file=stream)
    else:
        require(result == data["replay"], "Changed counts")
    print(args.case, result)
