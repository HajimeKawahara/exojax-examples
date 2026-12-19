"""Compare two fixed tangents on the identical leaves of the second physical turn."""

import argparse
import json
from pathlib import Path

import numpy as np

import compare_rce_p8_turns_2026_12_17 as prior
from compare_rce_p8_turns_2026_12_17 import ROOT, STUDY, digest, name, require, reviewed


def on_tree(record, start, leaves, tree, archive):
    """Number the current position zero on each side of this expansion."""
    ids = [start, *leaves]
    points = record["run"]["visited"]
    rows = record["measurements"]
    require(len(set(ids)) == len(ids) == 1+tree["steps"] and tree["retained"] in ids,
            "Invalid second turn indices")
    local = dict(record, tree=dict(tree, retained=ids.index(tree["retained"])),
                 run=dict(visited=[points[i] for i in ids]), measurements=[rows[i] for i in ids])

    def check(i):
        key = "results/rce_p8_"+rows[i]["tag"]+"_p7.npz"
        code = digest(ROOT/key)
        require(record["archive"][key] == archive.setdefault(key, code) == code
                and rows[i]["derivative_verified"] and rows[i]["score"]["passed"], "Changed anchor")
        with np.load(ROOT/key, allow_pickle=False) as data:
            require(np.array_equal(data["parameters"][0], points[i])
                    and np.array_equal(data["observed"], record["settings"]["observed"])
                    and np.array_equal(data["sigma"], record["settings"]["sigma"]), "Different target")
            head = dict(point=points[i], spectrum=data["prediction"][0], jacobian=data["spectral_jacobian"],
                        settings=record["settings"])
        return prior.compare(local, head, archive)

    original, refreshed = check(0), check(start)
    for field in ("edges", "selected", "seconds"):
        require(original[field] == refreshed[field], "Changed physical path")
    require(refreshed["errors"][0]["weighted_norm"] == 0., "Changed center")
    return dict(indices=ids, selected=refreshed["selected"], seconds=refreshed["seconds"], edges=refreshed["edges"],
                original=original["errors"], refreshed=refreshed["errors"])


def review():
    files = [STUDY/"continued_turn.json", STUDY/"turning_path.json"]
    record, parent = map(reviewed, files)
    first, second = record["trees"]
    cut = first["steps"]+1
    require(record["prefix_identical"] and record["settings"] == dict(parent["settings"], draws=2)
            and first == parent["tree"] and record["measurements"][:cut] == parent["measurements"]
            and record["run"]["events"][1]["theta"] == record["run"]["visited"][first["retained"]]
            and record["run"]["events"][2]["theta"] == record["run"]["visited"][second["retained"]]
            and first["retained"] and len(record["measurements"]) == cut+second["steps"], "Changed first turn")
    files.extend((__file__, prior.__file__, prior.tangent.__file__, prior.paired.__file__,
                  prior.tangent.linear_control.__file__, ROOT/"examples/_rce_wasp18b.py",
                  ROOT/"tools/rce/likelihood.py", ROOT/"results/replay_rce_p8_requests_2026_12_15.py"))
    archive = {name(f): digest(f) for f in files}
    result = on_tree(record, first["retained"], range(cut, len(record["measurements"])), second, archive)
    return dict(result, archive=archive, schema="exojax.p8-second-response/1",
                scope="Evaluate the initial and updated tangents on the measured trajectory. No proposals are changed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = review()
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2), file=stream)
    for key in ("original", "refreshed"):
        print(key, max(r["weighted_norm"] for r in report[key]), sum(not r["passed"] for r in report[key]))
