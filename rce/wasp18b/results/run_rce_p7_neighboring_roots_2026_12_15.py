"""Initialize the thermal test before binding the derivative and entropy evaluators."""

import argparse
from pathlib import Path
from unittest.mock import patch

import check_rce_p7_neighboring_roots_2026_12_15 as trial
from check_rce_p7_neighboring_roots_2026_12_15 import SIDES, bounded, measure, pin, require


FIRST = "results/rce_p7_neighboring_roots_2026_12_15_upper"


def run(side, path):
    require(pin(FIRST+".log")["sha256"] == "7d0c9360e1ac7f236ebdfa442780666b014f3a2444ac9f1da11d5d399ba71211"
            and pin(FIRST+".jsonl")["sha256"] == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "Changed original setup failure")
    prepare = bounded.prepare
    # The first check occurs with the solver alone. The frozen audit
    # requires the full four bindings after the model has been prepared.
    with patch.object(bounded, "prepare", lambda: prepare(before=True)), trial.experiment(side) as starts:
        print(side, starts, flush=True)
        measure.measure(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--side", choices=SIDES, required=True)
    args = parser.parse_args()
    run(args.side, args.path)
