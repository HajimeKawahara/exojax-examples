"""Add a separate proposal-selection check to the three short P7 audits."""

import argparse
import json
from pathlib import Path

import numpyro
from numpyro.infer import hmc_util

import analyze_rce_p7_pair_2026_12_15 as paired
import analyze_rce_p7_pilot_2026_12_15 as pilot
import check_rce_p7_conditional_2026_12_15 as conditional
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, require
import selection


def replay(rows, pair):
    plan = rows[0]["settings"]
    bank = {}
    for row in rows:
        if pair and row.get("stage") == "derivative":
            break
        if row["event"] != "resolved":
            continue
        if pair:
            paired.trial.accept(row["points"][::2], row, bank)
        else:
            pilot.trial.accept(row["points"], row["prediction"], row["response"], row["diagnostics"], bank)
    if pair:
        runs, score = [row["replay"]], paired.likelihood(plan)
    else:
        runs, score = rows[-1]["runs"], None
    require(len(runs) == len(plan["starts"]) and numpyro.__version__ == "0.19.0", "Unexpected trajectory")
    return [selection.check(plan, i, run, bank, likelihood=score) for i, run in enumerate(runs)]


def analyze(kind, source):
    driver = dict(paired=paired, pilot=pilot, conditional=conditional)[kind]
    before = pin(source)
    report = driver.analyze(source, partial=False)
    draws = replay(pilot.continuation.read_rows(source), kind == "paired")
    summaries = [report["trajectory"]] if kind == "paired" else report["trajectories"]
    for decisions, trajectories in zip(draws, summaries, strict=True):
        for d, t in zip(decisions["checks"], trajectories, strict=True):
            require((d["retained"], d["moving"], d["choices"]) == (t["retained"], t["moved"], t["steps"]),
                    "Tree and proposal audits differ")
    for source_file in (__file__, driver.__file__, pilot.__file__, pilot.continuation.__file__, selection.__file__):
        path = Path(source_file)
        digest = pin(path)["sha256"]
        key = str(path.resolve().relative_to(ROOT))
        require(report["archive"].setdefault(key, digest) == digest, "Changed selection code")
    require(before == pin(source), "Updated trajectory during audit")
    report.update(selection=draws, numpyro_version=numpyro.__version__, kernel_sha256=pin(hmc_util.__file__)["sha256"])
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("paired", "pilot", "conditional"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data = analyze(args.kind, args.source)
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(data, indent=2, allow_nan=False, sort_keys=True), file=stream)
    print({k: v for k, v in data.items() if not isinstance(v, (list, dict))})
    print("random selections", sum(d["draws"] for d in data["selection"]))
