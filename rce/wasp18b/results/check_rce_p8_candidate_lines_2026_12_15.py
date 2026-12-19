"""Check line opacity sampling and detector widths near the P7 candidate.

Keep a single independently audited P8 equilibrium and its response fixed
for each profile. The resolved arrays for detector trials come from the
native line-table pass and are verified against the saved R700 measurement.
"""

import argparse
from contextlib import contextmanager
from functools import lru_cache
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import analyze_rce_p8_pressure_2026_12_15 as grid
import replay_rce_p8_line_tables_2026_12_15 as lines
from replay_rce_p8_line_tables_2026_12_15 import audit, pin, read, require, run, verify


ROOT = run.ROOT
LEVELS = ("62", "122")


def source(name):
    require(name in LEVELS, "Expected a refined candidate column")
    return ROOT/("results/rce_p8_"+grid.tag(int(name))+"_p7.json")


def reference(a, values, report, level):
    t, dt, f, j = values
    require(a.layers == level == report["layers"] and t.shape == (level+1,) and dt.shape == (level+1, 3)
            and a.saved["variant_case"]["pressure_resample"]
            and report["model_fingerprint"] == a.saved["model_fingerprint"]
            and report["cell_source_reconstruction"]["restored"]
            and report["cell_source_reconstruction"]["helper"] == pin(lines.source.cell.__file__)
            and report["cell_source_reconstruction"]["driver"] == pin(lines.source.__file__),
            "Different spectral source or grid")
    with np.load(verify(report["measurements"])) as data:
        require(all(np.array_equal(data[k][0], v) for k, v in
                (("parameters", a.p), ("temperature_K", t), ("prediction", f)))
                and all(np.array_equal(data[k], v) for k, v in
                (("temperature_response", dt), ("spectral_jacobian", j),
                 ("observed", a.observed), ("sigma", a.sigma))), "Unmatched response")
        return SimpleNamespace(saved=a.saved, t=t, p=a.p), dict(data)


@lru_cache(maxsize=2)
def profile(name):
    path, n = source(name), int(name)
    a, values, result, files = grid.evaluate(n)
    require(result["after_equilibration"]["derivative_verified"]
            and files[str(path.relative_to(ROOT))] == pin(path)["sha256"], "Unverified P8 comparison")
    anchors, ref = reference(a, values, read(path), n)
    entries = [dict(path=str(ROOT/key), sha256=sha) for key, sha in files.items()]
    return anchors, ref, entries


def inputs(name):
    a, ref, files = profile(name)
    active = (*run.FILES, __file__, grid.__file__)
    return a, ref, run.checked.setup.unique_inputs([*map(pin, active), *files])


@contextmanager
def active():
    with patch.object(lines, "reference", source), patch.object(run, "inputs", inputs):
        yield


def widths(path, reference, operator):
    """Repeat only the detector step on the very same resolved spectrum."""
    final = read(path)
    native = final["order"].index("native")
    rows = []
    for key in [*final["parents"], pin(path)]:
        for item in read(verify(key))["chunks"]:
            with np.load(verify(item)) as data:
                require(data["index"] == len(rows), "Changed detector sample order")
                rows.append(data["flux"][native, :, int(bool(rows)):])
    flux = np.concatenate(rows, axis=1)
    require(len(rows) == 84 and flux.shape == (4, 681951) and np.isfinite(flux).all(), "Incomplete detector inputs")
    base = np.vstack((reference["prediction"][0], reference["spectral_jacobian"].T))
    result = {}
    for label, resolution in audit.instrument.instruments(operator["pixels"]):
        f, j = audit.instrument.saved.replay(dict(operator, spectra=flux[:1], tangents=flux[1:]), resolution)
        result[label] = audit.compare(base, np.vstack((f[0], j.T)), reference)
    nominal = result["R700"]
    require(nominal["max_sigma"] < 1.e-6 and max(nominal["relative_jacobian"]) < 1.e-4,
            "Different reference at R700")
    return result


def review(paths):
    names = [read(p)["branch"] for p in paths]
    require(names == list(LEVELS[:len(paths)]) and names, "Out of order")
    checked = lines.review(paths)
    operator, _, baseline = audit.instrument.anchor()
    require(checked["operator"] == baseline, "Different detector replay")
    for name, path in zip(names, paths, strict=True):
        a, ref, _ = profile(name)
        row = checked["branches"][name]
        row.update(parameters=a.p.tolist(), widths=widths(path, ref, operator))
    return dict(checked, schema="exojax.candidate-line-grids/1", completed_grids=names,
                scope="Corrected candidate profiles held fixed during the line and detector trials.",
                calibrated_line_spread_function=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    launch = commands.add_parser("run")
    launch.add_argument("name", choices=LEVELS)
    launch.add_argument("path", type=Path)
    test = commands.add_parser("review")
    test.add_argument("paths", type=Path, nargs="+")
    test.add_argument("--output", type=Path)
    args = parser.parse_args()
    with active():
        if args.mode == "run":
            with lines.active(args.name):
                inputs(args.name)
                args.path.touch(exist_ok=False)
                run.run(args.name, args.path, [], 84)
        else:
            outcome = review(args.paths)
            if args.output:
                require(outcome["completed_grids"] == list(LEVELS), "Missing candidate test")
                with args.output.open("x") as stream:
                    print(json.dumps(outcome, indent=2, sort_keys=True, allow_nan=False), file=stream)
            for name, data in outcome["branches"].items():
                print(name, data["native"]["max_sigma"],
                      [(k, x["fine"]["norm"]) for k, x in data["checks"].items()],
                      max(v["norm"] for v in data["widths"].values()))
