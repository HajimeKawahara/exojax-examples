"""Apply the verified gas retry while constructing each fixed P8 line column."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import analyze_rce_p8_line_tables_2026_12_15 as audit
import check_rce_p8_line_gas_2026_12_15 as gas
from preflight_rce_wasp18b_p8_opacity_completion import pin, read, require, verify


run = gas.line


@contextmanager
def checked():
    result = read(gas.RESULT)
    require(result["passed"] and result["tolerance"] == 3.e-14 and
            all(not r["centered"]["invalid"] for r in result["branches"].values()) and
            all(pin(f) in result["inputs"] for f in gas.FILES), "Unverified gas control")
    files = [verify(f) for f in result["inputs"]]
    api = gas.check.retry.gas
    profile = api.equilibrium_profile
    variant = run.validation.variant_column

    def construct(base, case):
        bounds = tuple(base.temperature_range)
        solve = gas.check.centered.element_basis.with_centering(
            profile, api.equilibrium, api.EquilibriumInit, bounds)
        with patch.object(api, "equilibrium_profile", solve):
            column = variant(base, case)
        require(api.equilibrium_profile is profile and tuple(column.temperature_range) == bounds
                and column.settings.chemistry_epsilon == result["tolerance"], "Changed gas configuration")
        return column

    with patch.object(run, "FILES", [*run.FILES, __file__, gas.RESULT, *files]), \
         patch.object(run.validation, "variant_column", construct):
        yield
    require(run.validation.variant_column is variant and api.equilibrium_profile is profile, "Binding changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    launch = commands.add_parser("run")
    launch.add_argument("branch", choices=("a", "b"))
    launch.add_argument("dest", type=Path)
    launch.add_argument("--previous", type=Path, nargs="*", default=[])
    launch.add_argument("--limit", type=int, default=84)
    review = commands.add_parser("review")
    review.add_argument("paths", type=Path, nargs="+")
    review.add_argument("--output", type=Path)
    args = parser.parse_args()
    with checked():
        if args.mode == "run":
            require(1 <= args.limit <= 84, "Invalid length")
            args.dest.touch(exist_ok=False)
            run.run(args.branch, args.dest, args.previous, args.limit)
        else:
            result = audit.analyze(args.paths)
            if args.output:
                require(set(result["branches"]) == {"a", "b"}, "Missing branch")
                with args.output.open("x") as stream:
                    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=stream)
            for k, v in result["branches"].items():
                print(k, v["native"]["max_sigma"], v["native"]["relative_jacobian"])
