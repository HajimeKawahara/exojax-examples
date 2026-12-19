"""Replay the original 62-layer inputs and the transferred 122-layer profile."""

from pathlib import Path
import runpy
from unittest.mock import patch

import check_rce_p8_extended_lines_2026_12_15 as first
import restart_rce_p8_pressure_2026_12_15 as second


def evaluate(n):
    if n == 62:
        return first.evaluate(n)
    second.require(n == second.N, "Expected one of the two refined grids")
    a, state, report, files = second.evaluate(n, extended=[n])
    for path in (__file__, first.__file__):
        p = first.pin(path)
        files[str(Path(p["path"]).relative_to(first.ROOT))] = p["sha256"]
    return a, state, report, files


if __name__ == "__main__":
    program = first.ROOT/"results/check_rce_p8_candidate_lines_2026_12_15.py"
    with patch.multiple(first.pressure, tag=second.tag, evaluate=evaluate):
        runpy.run_path(str(program), run_name="__main__")
