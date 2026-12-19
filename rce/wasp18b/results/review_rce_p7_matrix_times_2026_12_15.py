"""Review the nested nominal solve using its enclosing root event."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import compare_rce_p7_matrix_times_2026_12_15 as paired
from compare_rce_p7_matrix_times_2026_12_15 import ROOT, pin, require, trial


def nested(row, nominal, original):
    require(row["event"] == original["event"] == "root" and "event" not in nominal
            and nominal == row["comparison"]["nominal"]
            and nominal["parameters"] == row["parameters"] == original["parameters"]
            and nominal["path"] == original["path"], "Different nominal solve")
    return dict(nominal, event=row["event"])


def review(path):
    prepared, original = paired.setup()
    rows = list(map(json.loads, path.read_text().splitlines()))[1:-1]
    require(len(rows) == 6, "Incomplete pairs")
    recovery = trial.audit.audit.recovery
    check = recovery.root
    parents = iter(rows)
    verified = []

    def certify(row, p, seed, internal):
        if "event" not in row:
            parent = next(parents)
            row = nested(parent, row, original[0][parent["index"]])
            verified.append(parent["index"])
        return check(row, p, seed, internal)

    with patch.object(trial, "SETUP", lambda: prepared), patch.object(recovery, "root", certify):
        result = paired.review(path, prepared, original)
    require(verified == [r["index"] for r in result["tested"]], "Unaccounted nominal solve")
    result["archive"][str(Path(__file__).resolve().relative_to(ROOT))] = pin(__file__)["sha256"]
    result["nominal_events"] = verified
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = review(args.source)
    with args.output.open("x") as out:
        print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=out)
    print(report["total_seconds"], report["paired_ratio"])
