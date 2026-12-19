"""Compare independent P7 roots at the three initial candidate positions."""

import argparse
import json
from pathlib import Path

import numpy as np

import repeat_rce_p7_draws_2026_12_15 as control
import retry_rce_p7_grid_seed_2026_12_15 as grid
from retry_rce_p7_grid_seed_2026_12_15 import ROOT, pin, require, verify


def compare(rows, original):
    require(len(rows) == len(original) == 3, "Missing start")
    checks = []
    for i, (new, default) in enumerate(zip(rows, original)):
        dp = np.abs(np.subtract(new["parameters"], default["parameters"]))
        require(new["group"] == "candidate" and new["index"] == i and np.max(dp) <= 1.e-15
                and default["event"] == "root", "Different start")
        if new["event"] == "failed":
            result = dict(passed=False, error=new["error"])
        else:
            require(new["event"] == "root", "Unexpected result")
            result = control.audit.comparison(new, default, exact=False)
        checks.append(dict(index=i, maximum_parameter_difference=float(np.max(dp)), **result))
    return checks


def analysis(path):
    proof = control.AUDIT.with_name("grid_roots.json")
    data = json.loads(proof.read_text())
    require(data == grid.review(path, False), "Different trial")
    _, _, cases, _, _ = control.inputs()
    candidates = [None]*3
    for _, original, _, hits in cases:
        for stream, index in hits:
            if index == 0:
                require(candidates[stream] is None, "Repeated initial state")
                candidates[stream] = original
    raw = [r for r in control.first.rows(path) if r.get("group") == "candidate"]
    require(all(candidates), "Missing reference")
    checks = compare(raw, candidates)
    archive = data["archive"].copy()
    for p in (__file__, proof, control.PILOT, control.AUDIT, control.__file__, control.audit.__file__):
        item = pin(p)
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Conflicting source")
    return dict(schema="exojax.grid-starts/1", archive=archive, comparisons=checks,
                agreement=all(c["passed"] for c in checks), uniqueness_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = analysis(args.path)
    with args.output.open("x") as stream:
        print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False), file=stream)
    print(data["comparisons"])
