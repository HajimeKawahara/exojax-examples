"""Remeasure the 30 October P7 controls with the physical spectral Jacobian.

Keep both independently certified columns across the ambiguous seed switch.
The seed used at the midpoint is fixed for the two sides of each triplet.
"""

import argparse
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

import numpy as np

import measure_rce_p7_bank_2026_12_15 as bank
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify

HERE = ROOT / "results"
STORED = HERE / "develop_pull_recovery_2026-10-21_7tajjbmq/files/examples/_rce_wasp18b_continuation.py"
EXPERIMENTS = [HERE / f"rce_wasp18b_p8_{k}.json" for k in
               ("revalidated_switch_r1", "revalidated_prior", "branch_derivatives", "branch_spectra")]
ORIGINAL = bank.inputs
GROUPS = (((0,), (1,), (2,), (3,)), ((4,), (5,), (6,)),
          ((7, 8, 9), (10, 11, 12), (13, 14, 15), (16, 17, 18)))
SCOPE = "Fixed P7 profiles across six switch triplets, including two branches on one triplet, and 12 interior checks."


def history():
    files = {}
    for path in EXPERIMENTS:
        for item in read(path)["inputs"]:
            source = Path(item["path"])
            if source == ROOT / "examples/_rce_wasp18b_continuation.py":
                source = STORED
            if source not in files:
                files[source] = pin(source)
            require(files[source]["sha256"] == item["sha256"], "Historical input changed")
    return list(files.values())


def inputs():
    saved, _, files = ORIGINAL()
    switches, interior, roots, spectra = map(read, EXPERIMENTS)
    for report, size in ((switches, 18), (interior, 12)):
        plan = [p for d in report["design"] for p in d["points"]]
        require(report["status"] == "complete" and not report["resolved_spectra_evaluated"]
                and len(plan) == size and all(report[k] == saved["configuration"][k]
                for k in ("prior_lower", "prior_upper")), "Changed P7 test")
        for point, r in zip(plan, report["runs"], strict=True):
            chosen = r["attempts"][r["selected_attempt"]]
            require(r["policy_passed"] and all(r[k] == v for k, v in point.items()) and chosen["strict_root"]
                    and chosen["audit"]["finite_valid_returned_state"] and r["state"] == chosen["state"],
                    "Wrong historical state")
    require(switches["summary"]["overlap_disagree"] == ["switch_0_1/+1"] and
            roots["passed"] and spectra["passed"] and pin(EXPERIMENTS[2]) in spectra["inputs"]
            and [r["branch"] for r in roots["runs"]] == ["prior_18", "prior_10"], "Changed branch set")
    anchors = []
    for index, face in enumerate((1, 0, 2, 3, 1, 4, 5)):
        grid = switches["design"][face]
        center = switches["runs"][3*face+1]
        source = roots["runs"][index//4] if face == 1 else center
        require(source["parameters"] == center["parameters"] and all(
            p["side"] == i-1 for i, p in enumerate(grid["points"])), "Misplaced central root")
        anchors.append(dict(case=source, state=source["state"], axis=grid["axis"], points=grid["points"]))
    for r in interior["runs"]:
        anchors.append(dict(case=r, state=r["state"], points=[r]))
    return saved, anchors, [*files, *map(pin, [bank.__file__, __file__, *EXPERIMENTS]), *history()]


def points(config, group):
    for index, row in group:
        axis = row.get("axis", 0)
        p = np.asarray(row["case"]["parameters"])
        for entry in row["points"]:
            x = np.asarray(entry["parameters"])
            h = x[axis]-p[axis]
            direction = np.eye(3)[axis]
            require(np.array_equal(x, p+h*direction) and
                    np.all((x > config["prior_lower"]) & (x < config["prior_upper"])), "Invalid stencil")
            yield index, h, direction, x


def measure(part, path):
    start = monotonic()
    with path.open("x") as stream:
        def checkpoint(event):
            elapsed = monotonic()-start
            print(round(elapsed, 2), event, flush=True)
            require(elapsed < 25200., "Part budget exhausted")

        def record(event, **fields):
            if "report" in fields:
                fields["report"]["scope"] = SCOPE
            row = dict(event=event, elapsed_s=monotonic()-start, **fields)
            print(json.dumps(bank.job.serializable(row), allow_nan=False), file=stream, flush=True)

        try:
            with patch.multiple(bank, inputs=inputs, points=points, GROUPS=GROUPS):
                bank.run(part, record, checkpoint)
        except Exception as exc:
            record("failed", error=str(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", type=int, choices=range(len(GROUPS)))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    measure(args.part, args.output)
