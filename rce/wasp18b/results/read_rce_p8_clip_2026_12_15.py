"""Use the accepted coordinate binding to inspect the original line reader."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import locate_rce_p8_clip_2026_12_15 as scan
from locate_rce_p8_clip_2026_12_15 import ROOT, pin, require, setup, stream, verify

FIRST = ROOT / "results/rce_p8_clip_2026_12_15_b1.json"


def load(report):
    accepted, _ = setup.load_saved()
    manifest = setup.load_manifest(verify(accepted["manifest"]))
    original = setup.forward.prepare_column

    def coordinates(data, obs, *, stream_resolved):
        require(stream_resolved and obs is None and data is manifest, "Unexpected plan")
        return stream.load_streaming_opacities(data)

    with patch.object(setup.forward, "prepare_column", coordinates):
        _, plan = setup.prepare_accepted_column(manifest, None, report)
    require(setup.forward.prepare_column is original and report["diffgrid_compatibility"]["restored"]
            and len(plan.species) == 8 and len(plan.chunks) == len(plan.grids) == 84
            and len(plan.nu) == 681951, "Changed line grid or unrestored binding")
    return accepted["manifest"], plan


def locate(source, output):
    report = {}
    with patch.object(scan, "load", lambda: load(report)):
        scan.locate(source, output)
    data = scan.read(output)
    data.update(report)
    data["inputs"].extend(map(pin, [__file__, FIRST, FIRST.with_suffix(".log"),
                            ROOT/"results/diagnose_rce_wasp18b_p8_initialization.py"]))
    output.write_text(json.dumps(data, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    locate(args.source.resolve(), args.output)
