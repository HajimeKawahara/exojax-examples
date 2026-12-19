"""Repeat the line-table experiment with the corrected cell source binding.

The earlier CPU trial used the default transfer at a fixed corrected
temperature. Reproduce its full array audit and retain the difference
before interpreting changes in the line tables.
"""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import _rce_wasp18b as physical
import diagnose_rce_wasp18b_p8_cell_source_ncp_v3 as source
import retry_rce_p8_line_tables_2026_12_15 as previous
from retry_rce_p8_line_tables_2026_12_15 import audit, pin, read, require, run, verify


def reference(name):
    path = run.ROOT/f"results/rce_p8_corrected_checks_2026-12-06_{name}_spectrum.json"
    record = read(path)["cell_source_reconstruction"]
    require(record["helper"] == pin(source.cell.__file__) and record["driver"] == pin(source.__file__)
            and record["restored"] and record["finite_grid_thermal_reconstruction_changed"]
            and pin(path)["sha256"] == read(run.checked.ARCHIVE)["archive"][str(path.relative_to(run.ROOT))],
            "Different reference source")
    return path


@contextmanager
def active(name):
    original = run.setup.opened
    extra = [__file__, source.__file__, source.cell.__file__, reference(name)]

    @contextmanager
    def opened(report, save):
        with original(report, save) as state, source.configured(report):
            require(physical.absorption_fluxes is source.cell.absorption_fluxes, "Missing cell source")
            yield state
            require(physical.absorption_fluxes is source.cell.absorption_fluxes, "Source binding lost")
        require(report["cell_source_reconstruction"]["restored"], "Source binding not restored")

    with previous.checked(), patch.object(run.setup, "opened", opened), \
         patch.object(run, "FILES", [*run.FILES, *extra]):
        yield
    require(run.setup.opened is original, "Column binding not restored")


def prior(path):
    with previous.checked():
        require(physical.absorption_fluxes is not source.cell.absorption_fluxes, "Expected legacy source")
        result = read(path)
        require(result["branch"] == "a" and "cell_source_reconstruction" not in result,
                "Wrong control")
        _, ref, files = run.inputs("a")
        op, obs, _ = audit.instrument.anchor()
        archive = {}
        try:
            audit.review(path, op, obs, archive)
        except ValueError as error:
            require(str(error) == "Observation operator or reference changed", "Earlier validation failure")
        else:
            raise ValueError("The earlier check passed unexpectedly")
        values = np.asarray(result["data"][0])
        baseline = np.vstack((ref["prediction"][0], ref["spectral_jacobian"].T))
        change = audit.compare(values, baseline, ref)
        require(change["max_sigma"] >= 1.e-6 or max(change["relative_jacobian"]) >= 1.e-4,
                "Unexplained failure")
        return dict(schema="exojax.p8-line-source/1", archive=archive, difference=change,
            default_source_passed=False, temperature_fixed=True,
            scope="Default and corrected source reconstruction at the fixed A temperature and its derivative.")


def review(paths):
    parts = {}
    archive = {}
    for path in paths:
        saved = read(path)
        name = saved["branch"]
        require(name not in parts, "Repeated profile")
        with active(name):
            for record in [*saved["parents"], pin(path)]:
                segment = read(verify(record))
                control = segment["cell_source_reconstruction"]
                require(control["restored"] and control["helper"] == pin(source.cell.__file__)
                        and control["driver"] == pin(source.__file__)
                        and control["finite_grid_thermal_reconstruction_changed"], "Unverified cell source")
            result = audit.analyze([path])
        for file, digest in result.pop("archive").items():
            require(archive.setdefault(file, digest) == digest, "Conflicting source hashes")
        parts[name] = result.pop("branches")[name]
        if len(parts) == 1:
            shared = result
        require(shared == result, "Different measurement operator")
    require(len({r["model_sha256"] for r in parts.values()}) == 1, "Different physical models")
    return dict(shared, archive=archive, branches=parts, cell_source=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    launch = commands.add_parser("run")
    launch.add_argument("branch", choices=("a", "b"))
    launch.add_argument("dest", type=Path)
    launch.add_argument("--previous", type=Path, nargs="*", default=[])
    launch.add_argument("--limit", type=int, default=84)
    for name in ("review", "prior"):
        cmd = commands.add_parser(name)
        cmd.add_argument("paths", type=Path, nargs="+")
        cmd.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        require(1 <= args.limit <= 84, "Invalid segment length")
        with active(args.branch):
            args.dest.touch(exist_ok=False)
            run.run(args.branch, args.dest, args.previous, args.limit)
    else:
        record = prior(*args.paths) if args.mode == "prior" else review(args.paths)
        record["archive"][str(Path(__file__).resolve().relative_to(run.ROOT))] = pin(__file__)["sha256"]
        if args.output:
            require(args.mode == "prior" or set(record["branches"]) == {"a", "b"}, "Incomplete grid")
            with args.output.open("x") as stream:
                print(json.dumps(record, indent=2, sort_keys=True, allow_nan=False), file=stream)
        if args.mode == "prior":
            print(record["difference"])
        else:
            for key, row in record["branches"].items():
                print(key, row["native"], row["checks"])
