"""Audit the third A derivative without changing its automatic rejection."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import audit_rce_p8_clip_2026_12_15 as original
import measure_rce_p8_threshold_2026_12_15 as split
import check_rce_p8_third_stop_2026_12_15 as stop
from check_rce_p8_third_stop_2026_12_15 import ROOT, SOURCE, STOP, STUDY, capture, locate, pin, read, require, verify
from review_rce_p8_clip_classes_2026_12_15 import is_flat

REPORT = ROOT/"results/rce_p8_threshold_2026_12_15_a3_transfer.json"
PROOF = STUDY/"clip_transfer.json"


def classes(data, count):
    require(data["verified"] and locate.matched(data) and len(data["events"]) == count,
            "Nonmatching threshold counts")
    groups = data["constant_groups"]
    keys = [(g["chunk"], g["species"]) for g in groups]
    require(len(set(keys)) == len(keys) and all(g["count"] > 0 and 0 <= g["chunk"] < 84
            and len(g["indices_sha256"]) == 64 and g["minimum_gap_K"] > 2.e-8
            and g["rows"] == sorted(set(g["rows"])) and 0 <= min(g["rows"]) <= max(g["rows"]) < 450
            for g in groups), "Inconsistent constant groups")
    locations = {(e["species"], e["chunk"], e["row"], e["column"]) for e in data["events"]}
    require(len(locations) == count and not any(is_flat(e) for e in data["events"]),
            "Repeated or constant spectral event")
    return dict(widened=data["wide_total"], nonconstant=count,
                exact_constants=sum(g["count"] for g in groups),
                minimum_gap_K=min((g["minimum_gap_K"] for g in groups), default=None))


def review():
    require(pin(STOP)["sha256"] == "95fc4cdca19f13c93fd6f1d60e0b10432b21c974260467f85b35060d2a143dc4",
            "Changed rejection")
    prior = read(STOP)
    state = read(REPORT)
    scan = read(verify(state["location"]))
    check, _, _, _ = locate.check(SOURCE)
    require(prior["source"] == scan["source"] == state["source"] == check["source"]
            and prior["branch"] == "a" and prior["position"] == 3 and scan["inputs"] == check["inputs"]
            and scan["schema"] == check["schema"] and not prior["numerical_exclusion"],
            "Unpaired measurement")
    # The original interval audit reads clip_stop.json from the study directory.
    # Select the A3 directory and keep all its tests and the earlier B receipt.
    require(state["block_size"] == split.BLOCK and pin(split.__file__) in state["inputs"],
            "Unverified block size")
    with patch.object(original, "STUDY", STUDY), patch.object(original.response, "validate", split.validate):
        result = original.review(REPORT)
    groups = classes(scan, len(result["locations"]))
    files = [__file__, stop.__file__, locate.__file__, ROOT/"results/review_rce_p8_clip_classes_2026_12_15.py"]
    capture(result["archive"], map(pin, files))
    for key, digest in result["archive"].items():
        verify(dict(path=str(ROOT/key), sha256=digest))
    return dict(result, classes=groups, branch=prior["branch"], position=prior["position"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    evidence = review()
    if args.output:
        with args.output.open("x") as out:
            print(json.dumps(evidence, allow_nan=False, indent=2, sort_keys=True), file=out)
    print(evidence["classes"], evidence["comparison"], evidence["exact_counts"], evidence["local_clip_check"])
