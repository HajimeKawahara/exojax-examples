"""Cross-check one exact opacity window against measured P7 spectra."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic

import numpy as np

import _rce_p7_line_window_2026_12_15 as resident
import check_rce_p7_face_2026_12_15 as face
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify

trial = face.trial
FACE = face.initial.STUDY/"face.json"
DATA = ROOT/"results/rce_p7_face_2026_12_15.jsonl"
DESIGN = (("load", [0]), ("hit", [0]), ("hit", [1, 6]), ("stream", [1, 14]), ("hit", [6, 1]))
KEYS = ("sigma", "manifest", "observation_sha256", "prior_lower", "prior_upper", "parameters", "runtime")
FILES = [__file__, resident.__file__, resident.line_window.__file__, resident.shared.__file__, face.__file__,
         ROOT/"tests/rce_study/test_line_window.py", ROOT/"src/exojax/opacity/diffgrid/core.py",
         ROOT/"examples/_rce_wasp18b_streaming.py", FACE, DATA, trial.controls.REFERENCE, trial.controls.RESULT]


def inputs():
    audit = read(FACE)
    require(audit["common_fit"] and audit == trial.job.serializable(face.analyze(DATA)),
            "Missing physical controls")
    verified = trial.controls.verified()
    # Spectra alone do not bind the three extra functions of a root solve.
    spectral_runtime = read(trial.controls.MEASURED)["runtime"]
    files = list(map(pin, FILES))+verified["inputs"]
    for key, value in audit["archive"].items():
        files.append(pin(verify(dict(path=ROOT/key, sha256=value))))
    profiles = []
    for path in (DATA, trial.controls.REFERENCE):
        rows = list(map(json.loads, path.read_text().splitlines()))
        if not profiles:
            reference = rows[0]["report"]
        require(all(rows[0]["report"][k] == reference[k] for k in KEYS if k != "runtime"),
                "Different atmosphere or observation")
        roots = {tuple(r["parameters"]):r for r in rows if r["event"] == "root"}
        for row in rows:
            if row["event"] == "resolved":
                bank = {}
                d = row["diagnostics"]
                trial.accept(row["points"], row["prediction"], row["response"], d, bank)
                for i, (p, (f, j)) in enumerate(bank.items()):
                    profiles.append((roots[p], f, j, d["near_clip_counts"][i]))
    require(len(profiles) == 18 and profiles[14][0]["parameters"] == reference["parameters"],
            "Wrong nominal or boundary points")
    return profiles, dict(reference, runtime=spectral_runtime), files


def measure(path):
    records, _, files = inputs()
    report = dict(inputs=files)
    start = monotonic()

    def checkpoint(label):
        elapsed = monotonic()-start
        print(round(elapsed, 2), label, flush=True)
        require(elapsed < 24000., "Window experiment budget")

    with path.open("x") as f:
        def save(**row):
            print(json.dumps(trial.job.serializable(row), allow_nan=False), file=f, flush=True)

        with trial.gas.opened(report, checkpoint) as (column, context, _):
            with trial.job.model.accepted_coefficient_reader(column, report):
                evaluate = resident.prepare(column)
                save(event="model", report=report)

                def chunk(i, count, seconds):
                    if i == 1 or i%10 == 0 or i == count:
                        checkpoint(f"{i}/{count} {seconds:.4g}")

                for expected, indices in DESIGN:
                    roots = [records[i][0] for i in indices]
                    points = [r["parameters"] for r in roots]
                    clock = monotonic()
                    flux, jac, details = evaluate(np.array([r["temperature"] for r in roots]), points,
                        [r["temperature_response"] for r in roots], chunk)
                    trial.accept(points, flux, jac, details, {})
                    save(event="spectrum", indices=indices, prediction=flux, response=jac,
                         diagnostics=details, seconds=monotonic()-clock,
                         reads=report["coefficient_compatibility"]["reads"])
                    checkpoint(details["mode"])
                    require(expected == details["mode"], "Wrong access path")
        for item in files:
            verify(item)
        save(event="complete", report=report)


def compare(row, records, sigma):
    d = row["diagnostics"]
    batch = [records[i] for i in row["indices"]]
    points = [r[0]["parameters"] for r in batch]
    trial.accept(points, row["prediction"], row["response"], d, {})
    require(d["near_clip_counts"] == [r[3] for r in batch], "Changed clipping")
    f, j = (np.stack([r[k] for r in batch]) for k in (1, 2))
    error = np.max(abs((f-row["prediction"])/sigma))
    diff = np.linalg.norm((j-row["response"])/sigma[:, None], axis=1)
    relative = np.max(diff/np.maximum(1., np.linalg.norm(j/sigma[:, None], axis=1)))
    require(error < 1.e-6 and relative < 1.e-4, "Spectrum or response changed")
    return dict(indices=row["indices"], seconds=row["seconds"], mode=d["mode"], reads=row["reads"],
                spectrum_sigma=float(error), relative_response=float(relative))


def review(path):
    before = pin(path)
    controls, meta, files = inputs()
    first, *runs, last = map(json.loads, path.read_text().splitlines())
    report = last["report"]
    require(first["event"] == "model" and last["event"] == "complete" and report["inputs"] == files
            and all(report[k] == first["report"][k] == meta[k] for k in KEYS)
            and report["gas_binding_restored"] and all(report[k]["restored"] for k in
                ("execution_adapter", "merged_continuation_execution",
                 "coefficient_compatibility", "diffgrid_compatibility")), "Different atmosphere")
    checks, reads = [], 0
    pairs = runs[0]["diagnostics"]
    grid, lower = (np.asarray(pairs[key]) for key in ("inverse", "lower_indices"))
    require(grid.shape == (16,) and sha256(grid.tobytes()).hexdigest() ==
            "80f8e31b55d0758b770cc473e7a948b74eeef837f736468b3473d45d4a4ea07d"
            and lower.shape == (32,)
            and 0 < pairs["retained_bytes"] < 6*2**30, "Invalid opacity window")
    for (kind, group), row in zip(DESIGN, runs, strict=True):
        d = row["diagnostics"]
        reads += 672*(kind != "hit")
        require(row["event"] == "spectrum" and row["indices"] == group and d["mode"] == kind
                and row["seconds"] > 0. and row["reads"] == reads and all(d[k] == pairs[k] for k in
                    ("inverse", "lower_indices", "retained_bytes")), "Wrong read or temperature selection")
        t = np.array([controls[i][0]["temperature"] for i in group])[:, :-1]
        intervals = np.sum((1./t[:, :, None]) >= grid, axis=2)-1
        require(bool(np.all(intervals == lower)) == (kind != "stream"), "Different interpolation interval")
        checks.append(compare(row, controls, np.array(meta["sigma"])))
    require(report["coefficient_compatibility"]["reads"] == reads, "Unaccounted table reads")
    archive = {}
    for item in [before, *files, report["manifest"]]:
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Changed source")
    return dict(schema="exojax.p7-window/1", archive=archive, checks=checks, lower_indices=lower.tolist(),
        retained_bytes=pairs["retained_bytes"], reads=reads, full_reads=672*len(DESIGN),
        scope="Eight spectra on four measured profiles. Timing includes spectral transfer and shared chemistry.",
        prior_changed=False, nonlinear_solve_timed=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "plan":
        records, _, files = inputs()
        print(len(files), [records[k][0]["parameters"] for k in (0, 1, 6, 14)])
    elif args.mode == "run":
        measure(args.path)
    else:
        result = review(args.path)
        if args.output:
            with args.output.open("x") as stream:
                print(json.dumps(result, indent=2, allow_nan=False, sort_keys=True), file=stream)
        print(result["checks"], result["retained_bytes"])
