"""Run the existing detector tests against the audited extended pressure solves."""

from pathlib import Path
import runpy
from unittest.mock import patch

import continue_rce_p8_corrections_2026_12_15 as extended
from extend_rce_p8_corrections_2026_12_15 import ROOT, pin, pressure, require


def evaluate(n):
    require(n in (62, 122), "Expected a refined grid")
    a, state, result, files = extended.evaluate(n, extended=[n])
    files[str(Path(__file__).resolve().relative_to(ROOT))] = pin(__file__)["sha256"]
    return a, state, result, files


if __name__ == "__main__":
    program = ROOT/"results/check_rce_p8_candidate_lines_2026_12_15.py"
    with patch.multiple(pressure, tag=extended.tag, evaluate=evaluate):
        runpy.run_path(str(program), run_name="__main__")
