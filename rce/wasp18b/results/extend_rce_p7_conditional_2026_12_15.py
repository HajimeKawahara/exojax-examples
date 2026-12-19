"""Continue the three conditional paths without adapting again or replacing a state."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import analyze_rce_p7_selection_2026_12_15 as selection
import check_rce_p7_current_2026_12_15 as current
import trajectory_prefix
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


initial = selection.conditional
audit = selection.pilot
carry = audit.continuation
SOURCE = ROOT/"results/rce_p7_conditional_2026_12_15.jsonl"
RESULT = initial.STUDY/"conditional.json"


@contextmanager
def extend(draws, fixed_path=None):
    require(draws >= 4, "Need at least four draws for split diagnostics")
    source, result = SOURCE, RESULT
    if fixed_path:
        import check_rce_p7_fixed_2026_12_15 as fixed
        source, result = fixed_path, initial.STUDY/"fixed.json"
    before, proof = pin(source), pin(result)
    verified = fixed.review(source) if fixed_path else selection.analyze("conditional", source)
    require(read(result) == verified, "Changed conditional replay")
    old = carry.read_rows(source)
    verify(before)
    verify(proof)
    retained = old[1:-1]
    batches = [r["replay"] for r in retained if r["event"] == "batch"]
    require(batches and retained[-1]["event"] == "resolved" and old[-1]["event"] == "complete",
            "No complete pilot")
    meta, plan, files = initial.experiment()
    require(plan == old[0]["settings"] and files == old[0]["report"]["inputs"]
            and (plan["warmup"], plan["draws"]) == ((0, 1) if fixed_path else (1, 2)),
            "Changed starting experiment")
    settings = dict(plan, draws=draws, extension=dict(first=before, pilot_draws=plan["draws"],
                    copied_events=len(retained), copied_states=verified["independent_states"]))
    inputs = [*files, before, proof, pin(__file__), pin(trajectory_prefix.__file__), *carry.lineage(old[0], old)]
    scope = "Three continued P7 paths with the same conditional inputs, keys and settings as the pilot."
    header = dict(old[0], settings=settings, report=dict(old[0]["report"], inputs=inputs, scope=scope))
    header.pop("continuation", None)
    original = audit.trial.run

    def configure():
        return meta, settings.copy(), inputs

    def launch(record, checkpoint):
        def emit(event, **fields):
            if "report" in fields:
                fields["report"]["scope"] = initial.SCOPE
            record(event, **fields)
        original(emit, checkpoint)

    check = trajectory_prefix.replay_both(audit.replay, old[-1]["runs"], batches)
    with patch.multiple(initial, experiment=configure, SCOPE=scope), patch.object(audit, "replay", check), \
         patch.multiple(audit.trial, experiment=configure, run=launch):
        yield header, retained
    verify(before)
    verify(proof)


def prepare(output, prior):
    """Copy physical observations verbatim and declare the larger stopping count."""
    header, retained = prior
    with output.open("x") as f:
        for row in [header, *retained]:
            print(json.dumps(row, allow_nan=False), file=f)
    return initial.analyze(output, partial=True)


def origin(source, prior):
    records = carry.read_rows(source)
    base, retained = prior
    carry.lineage(records[0], records)
    require(carry.model(records[0]) == carry.model(base) and records[1:1+len(retained)] == retained,
            "Different starting experiment or physical prefix")
    return records


def review(source, prior):
    origin(source, prior)
    audit_result = selection.analyze("conditional", source)
    audit_result.update(schema="exojax.rce-extended/1", prefix_identical=True,
                        short_diagnostic=True, inference_ready=False)
    return audit_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "resume", "check", "review"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fixed", type=Path, help="Use the pilot verified by fixed.json")
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--seconds", type=int, default=20500)
    args = parser.parse_args()
    require(0 < args.seconds <= 23000, "Invalid physical budget")
    driver = current
    if args.fixed:
        import check_rce_p7_fixed_2026_12_15 as driver
    with driver.active(), extend(args.draws, args.fixed) as prior:
        if args.mode == "prepare":
            print(prepare(args.source, prior))
        else:
            origin(args.source, prior)
            if args.mode == "resume":
                require(args.output, "New output required")
                initial.analyze(args.source, partial=True)
                carry.resume("pilot", args.source, args.output, args.seconds)
            elif args.mode == "check":
                print(initial.analyze(args.source, partial=True))
            else:
                result = review(args.source, prior)
                if args.output:
                    with args.output.open("x") as stream:
                        print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True), file=stream)
                print(result["calls"], result["independent_states"], result["moving_draws"])
