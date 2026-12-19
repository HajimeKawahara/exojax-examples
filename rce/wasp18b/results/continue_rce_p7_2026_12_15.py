"""Resume a bounded P7 run at the last independently checked spectral batch."""

import argparse
import json
from pathlib import Path
from time import monotonic
from unittest.mock import patch

from preflight_rce_wasp18b_p8_opacity_completion import pin, require, verify


def read_rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def model(record):
    return {k: v for k, v in record.items() if k not in ("elapsed_s", "continuation")}


def boundary(rows):
    require(rows and rows[0]["event"] == "model" and all(
        r["event"] in {"batch", "root", "resolved"} for r in rows[1:]), "Failed or closed job")
    end = max((i for i, row in enumerate(rows) if row["event"] == "resolved"), default=0)
    require(end > 0, "No measured batch")
    return end


def lineage(initial, rows):
    """Check every copied record and return archive pins, including discarded tails."""
    seen = set()
    pins = []
    while "continuation" in initial:
        info = initial["continuation"]
        entry = info["parent"]
        path = verify(entry)
        require(path not in seen and info["driver"] == pin(__file__), "Changed checkpoint chain")
        seen.add(path)
        pins.extend((entry, info["driver"], info["review"]))
        verify(info["review"])
        parent = read_rows(path)
        end = boundary(parent)
        require(info["last_resolved"] == end and model(parent[0]) == model(initial)
                and parent[1:end+1] == rows[1:end+1], "Changed prefix or atmosphere")
        initial, rows = parent[0], parent
    return pins


class Pause(Exception):
    """Voluntary stop after writing a complete batch."""


def resume(kind, source, output, seconds):
    import analyze_rce_p7_pilot_2026_12_15 as pilot_audit
    import analyze_rce_p7_resumed_2026_12_15 as fit_audit

    is_pilot = kind == "pilot"
    review = pilot_audit if is_pilot else fit_audit
    experiment = review.trial if is_pilot else review.resume
    module, key = (experiment, "batch") if is_pilot else (experiment.job, "fit_round")
    original = getattr(module, key)
    accept = pilot_audit.trial.accept
    start = monotonic()
    previous = pin(source)
    rows = read_rows(source)
    end = boundary(rows)
    lineage(rows[0], rows)
    counts = review.analyze(source, partial=True)
    expected = counts["spectra"] if is_pilot else counts[0]
    verify(previous)
    info = dict(parent=previous, driver=pin(__file__), review=pin(review.__file__),
                last_resolved=end, seconds=seconds)
    pending = False

    def request(settings, bank):
        nonlocal pending
        if pending:
            for row in rows[1:end+1]:
                if row["event"] == "resolved":
                    accept(row["points"], row["prediction"], row["response"], row["diagnostics"], bank)
            require(len(bank) == expected, "Missing measurements")
            pending = False
        return original(settings, bank)

    def checkpoint(stage):
        print(round(monotonic()-start, 2), stage, flush=True)

    with output.open("x") as stream:
        def write(row):
            print(json.dumps(row, allow_nan=False), file=stream, flush=True)

        def record(event, **fields):
            nonlocal pending
            row = experiment.job.serializable(dict(event=event, elapsed_s=monotonic()-start, **fields))
            if event == "model":
                require(model(row) == model(rows[0]), "Different physical setup on restart")
                write(dict(row, continuation=info))
                for old in rows[1:end+1]:
                    write(old)
                pending = True
                checkpoint(f"restored {expected} spectra")
            else:
                require(not pending, "Missing replay")
                write(row)
                if event == "resolved" and monotonic()-start >= seconds:
                    raise Pause

        try:
            with patch.object(module, key, request):
                experiment.run(record, checkpoint)
        except Pause:
            checkpoint("budget stop after complete spectral batch")
        except Exception as exc:
            write(dict(event="failed", elapsed_s=monotonic()-start, error=str(exc)))
            raise
    require(getattr(module, key) is original, "Unrestored request handler")
    verify(previous)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("pilot", "fit"))
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=int, default=23000)
    args = parser.parse_args()
    require(0 < args.seconds <= 23000, "Invalid continuation budget")
    resume(args.kind, args.source, args.output, args.seconds)
