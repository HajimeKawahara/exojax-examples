"""Bound the size of each transfer calculation for a large threshold scan.

The final absolute error sum and the 121-bin comparison include every
nonconstant event together, even across block boundaries.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import measure_rce_p8_clip_2026_12_15 as response
import locate_rce_p8_threshold_2026_12_15 as locate
from check_rce_p8_third_stop_2026_12_15 import SOURCE, pin, read, require, verify

EFFECTS = response.effects
# All 385 nonconstant events then use the same compiled shape.
BLOCK = 77


def validate(location):
    stats = read(location)
    saved = read(verify(stats["source"]))
    expected, _, _, _ = locate.check(SOURCE)
    n = len(stats["events"])
    require(stats["source"] == pin(SOURCE) and stats["verified"]
            and stats["diagnostics"] == saved["diagnostics"] and locate.matched(stats)
            and stats["inputs"] == expected["inputs"] and stats["root"] == saved["root"]
            and min(stats["split"]) > 0 and 256 < n <= 2048, "Unexpected large event list")
    for item in stats["inputs"]:
        verify(item)
    return stats, saved


def blocks(column, value, directions, payload, events):
    output = []
    for start in range(0, len(events), BLOCK):
        rows = slice(start, start+BLOCK)
        part = {k: (inv, f[..., rows], g[..., rows], floor)
                for k, (inv, f, g, floor) in payload.items()}
        output.append(EFFECTS(column, value, directions, part, events[rows]))
    return [np.concatenate(v, axis=-1) for v in zip(*output, strict=True)]


def run(source, output):
    with patch.multiple(response, effects=blocks, validate=validate):
        response.measure(source, output)
    data = read(output)
    require(data["stage"] == "complete" and response.effects is EFFECTS, "Incomplete transfer")
    data.update(block_size=BLOCK)
    data["inputs"].append(pin(__file__))
    output.write_text(json.dumps(data, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
