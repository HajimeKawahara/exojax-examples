"""Supply the missing JSON reader without changing the recorded front trial."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import measure_rce_p8_front_2026_12_15 as trial
from preflight_rce_wasp18b_p8_opacity_completion import pin, read, require


FILES = [*trial.FILES, __file__]


def audit(path):
    require(pin(__file__) in read(path)["inputs"], "Missing front audit adapter")
    with patch.object(trial, "read", read, create=True):
        result = trial.audit(path)
    result["inputs"].append(pin(__file__))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("controls", "run", "audit"), required=True)
    parser.add_argument("--branch", choices=("a",))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument("--max-seconds", type=float, default=3900)
    args = parser.parse_args()
    if args.mode == "run":
        trial.execute(args, trial.SCHEMA, trial.run, FILES)
    else:
        result = trial.controls() if args.mode == "controls" else audit(args.source)
        if args.mode == "controls":
            result["inputs"].append(pin(__file__))
        with args.output.open("x") as stream:
            json.dump(dict(result, status="complete", hmc_ready=False), stream, indent=2, allow_nan=False)
            stream.write("\n")
