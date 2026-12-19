"""Measure the accuracy of one fixed tangent on the two physical P8 trees."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np

import analyze_rce_p7_tangent_2026_12_15 as tangent
import compare_rce_p7_steps_2026_12_16 as paired
from replay_rce_p8_requests_2026_12_15 import ROOT, STUDY, digest, name, require, reviewed


def compare(record, head, archive):
    plan, tree = record["settings"], record["tree"]
    points = record["run"]["visited"]
    require(record["layers"] == 122 and len(points) == tree["steps"]+1 and not record["hmc_ready"]
            and plan["inverse_mass"] == head["settings"]["inverse_mass"], "Different physical target")
    bank, seconds = {}, []
    for i, row in enumerate(record["measurements"]):
        tag = row.get("tag", f"candidate_path_2026_12_15_122_{i}")
        base = "results/rce_p8_"+tag

        def checked(suffix):
            key = base+suffix
            code = digest(ROOT/key)
            require(code == record["archive"][key] == archive.setdefault(key, code), "Changed measurement")
            return ROOT/key

        status = json.loads(checked("_status.json").read_bytes())
        require(status["status"] == "complete" and row["derivative_verified"] and row["root"]["passed"]
                and not row["active"] and row["parameters"] == points[i], "Unverified response")
        end, start = (datetime.fromisoformat(status[t+"_utc"]) for t in ("finished", "started"))
        seconds.append((end-start).total_seconds())
        with np.load(checked("_p7.npz")) as z:
            require(np.array_equal(z["parameters"][0], points[i]) and np.array_equal(z["observed"], plan["observed"])
                    and np.array_equal(z["sigma"], plan["sigma"]), "Inconsistent physical coordinates")
            bank[tuple(points[i])] = z["prediction"][0], z["spectral_jacobian"]
    require(len(bank) == len(seconds) == len(points) and min(seconds) > 0., "Incomplete path")
    errors = tangent.compare(head, plan, bank)
    logits = np.log(np.subtract(points, plan["lower"]))-np.log(np.subtract(plan["upper"], points))
    edges = paired.increments(plan, bank, points, logits, tree["directions"])
    energy = np.array([e["cumulative"] for e in edges])
    require(abs(np.max(abs(energy))-tree["maximum_energy_error"]) < 1.e-8
            and abs(np.mean(np.exp(np.minimum(0., -energy)))-tree["acceptance"]) < 1.e-8,
            "Inconsistent energy or acceptance")
    return dict(errors=errors, edges=edges, seconds=seconds, selected=tree["retained"],
                within_budget=all(v["passed"] for v in errors))


def review():
    files = [STUDY/(k+".json") for k in ("candidate_metric", "candidate_path", "turning_path")]
    metric, shallow, deep = map(reviewed, files)
    files.extend((__file__, tangent.__file__, paired.__file__, tangent.linear_control.__file__,
                  ROOT/"examples/_rce_wasp18b.py", ROOT/"tools/rce/likelihood.py"))
    archive = {name(f): digest(f) for f in files}
    plan = shallow["settings"]
    require(dict(plan, step_size=.48, max_depth=8) == deep["settings"] and plan["step_size"] == .12
            and plan["max_depth"] == 2 and shallow["run"]["visited"][0] == deep["run"]["visited"][0]
            and metric["tests"]["diagonal"]["validation"], "Different controls")
    key, = [k for k in metric["archive"] if k.endswith("_p7.npz")]
    archive[key] = digest(ROOT/key)
    require(archive[key] == metric["archive"][key] == shallow["archive"][key], "Changed tangent")
    with np.load(ROOT/key) as z:
        require(np.array_equal(z["parameters"][0], plan["starts"][0]) and np.array_equal(z["observed"], plan["observed"])
                and np.array_equal(z["sigma"], plan["sigma"]), "Different injection or errors")
        head = dict(point=z["parameters"][0], spectrum=z["prediction"][0], jacobian=z["spectral_jacobian"], settings=plan)
    return dict(schema="exojax.p8-tangent/1", archive=archive, shallow=compare(shallow, head, archive),
                deep=compare(deep, head, archive), scope="Measured 122-layer paths including one shared initial state. "
                "Times cover each physical service and its audits, excluding scheduling and CPU request replay.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = review()
    if args.output:
        with args.output.open("x") as file:
            print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=file)
    for key in ("shallow", "deep"):
        item = report[key]
        print(key, item["within_budget"], sum(item["seconds"][1:]), max(e["weighted_norm"] for e in item["errors"]))
