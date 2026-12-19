"""Find the nonconstant cubics behind a stopped corrected spectrum.

Repeat every coefficient lookup and the two threshold tests. Group widened
candidates only if their four values are exactly the common floor, all four
slopes vanish and the temperature uncertainty stays within the interval.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import jax
import numpy as np

import classify_rce_p8_clip_2026_12_15 as classify
from classify_rce_p8_clip_2026_12_15 import model, pin, read, reader, require, scan, stream, verify
from locate_rce_p8_clip_2026_12_15 import ROOT, setup, tables


def check(source):
    saved = read(source)
    receipt = source.with_name(source.stem+"_audit.json")
    audit = read(receipt)
    root_path = verify(saved["root"])
    root = read(root_path)
    proof = root_path.with_name(root_path.stem+"_audit.json")
    passed = read(proof)
    inputs = [source, receipt, root_path, proof, verify(saved["measurements"]), verify(saved["request"])]
    require(saved["status"] == audit["status"] == passed["status"] == root["status"] == "complete"
            and pin(source) in audit["inputs"] and audit["evidence_audit_passed"]
            and audit["branch"] == saved["branch"] == root["branch"]
            and saved["comparisons"] == audit["comparisons"] and len(audit["comparisons"]) == 2
            and all(len(c["checks"]) == 2 and all(x["passed"] for x in c["checks"]) for c in audit["comparisons"])
            and root["request"] == saved["request"] and passed["root_verified"]
            and saved["root_audit"] == pin(proof) and not audit["physical_response_verified"]
            and saved["contexts_restored"] and saved["replay_sigma"] < 1.e-6,
            "Different or unresolved physical checks")
    diag = saved["diagnostics"]
    require(diag["all_chunk_coefficients_verified"] and diag["chunk_count"] == 84
            and diag["resolving_power"] == 700. and np.shape(diag["splitting_clip_counts"]) == (1, 3)
            and np.any(diag["splitting_clip_counts"]), "No threshold stop")
    with np.load(inputs[4]) as z:
        t = z["temperature_K"][0]
        dt = z["temperature_response"]
        require(np.array_equal(t, root["points"][0]["temperature_K"])
                and np.array_equal(z["parameters"][0], root["points"][0]["parameters"])
                and np.all(np.isfinite(dt)) and dt.shape == (len(t), 3), "Different state")
    p = np.array(root["pressure_nodes_bar"])[:-1]
    require(p.shape == t[:-1].shape and jax.default_backend() == "cpu" and jax.config.x64_enabled,
            "Different grid or execution")
    files = [*inputs, __file__, classify.__file__, reader.__file__, scan.__file__, stream.__file__,
             setup.__file__, model.__file__, tables.core.__file__, ROOT/"results/diagnose_rce_wasp18b_p8_initialization.py"]
    return dict(schema="exojax.p8-threshold-scan/1", source=pin(source), root=pin(root_path),
                inputs=list(map(pin, files)), diagnostics=diag, near=0, split=[0]*3, chunks=0,
                constant_groups=[], events=[], verified=False, wide_total=0), p, t[:-1], dt[:-1]/t[:-1, None]


def partition(report, table, mapping, t, dt, grid, chunk, name):
    logt = np.log(t)
    near, split, broad, valid, k = scan.examine(logt, dt, table, mapping)
    require(bool(valid), "Nonfinite line response")
    ids = np.argwhere(np.asarray(broad))
    report["near"] += int(near)
    report["split"] = (np.asarray(report["split"])+np.asarray(split)).tolist()
    report["wide_total"] += len(ids)
    if len(ids):
        flat = classify.constant(table, mapping, k, ids)
        if any(flat):
            ix = ids[flat]
            rows = np.unique(ix[:, 0])
            nodes = np.asarray(k)[rows]
            knots = 1./np.asarray(table[0])
            gap = min(np.min(knots[nodes]-t[rows]), np.min(t[rows]-knots[nodes+1]))
            require(gap > 2.e-8, "Constant interval touches a knot")
            report["constant_groups"].append(dict(chunk=chunk, species=name, rows=rows.tolist(),
                count=len(ix), minimum_gap_K=float(gap), indices_sha256=sha256(ix.tobytes()).hexdigest()))
        for r, w in ids[~flat]:
            event = scan.detail(table, grid, mapping, r, w, int(k[r]), logt, dt)
            report["events"].append(dict(event, chunk=chunk, species=name))


def matched(report):
    d = report["diagnostics"]
    count = sum(g["count"] for g in report["constant_groups"])
    return (report["chunks"] == 84 and report["near"] > 0
            and d["near_clip_counts"] == [[report["near"]]*3]
            and d["splitting_clip_counts"] == [report["split"]]
            and report["wide_total"] == count+len(report["events"])
            and report["diffgrid_compatibility"]["restored"]
            and report["coefficient_compatibility"]["reads"] == 672
            and report["coefficient_compatibility"]["restored"])


def locate(source, output):
    start = monotonic()
    report, p, t, dt = check(source)
    with output.open("x"):
        pass

    def save():
        report["seconds"] = monotonic()-start
        output.write_text(json.dumps(report, allow_nan=False))
        print(round(report["seconds"], 1), report["chunks"], report["near"], report["split"],
              len(report["events"]), report["wide_total"], flush=True)
        require(report["seconds"] < 20000., "Threshold scan budget")

    save()
    report["manifest"], plan = reader.load(report)
    report["verified_tables_sha256"] = sha256(json.dumps(plan.provenance["file_sha256"],
        sort_keys=True).encode()).hexdigest()
    mapping = stream.pressure_interpolation(plan.source_pressure, p)
    with model.accepted_coefficient_reader(SimpleNamespace(resolved_stream=plan), report):
        for i, grid in enumerate(plan.grids):
            for name in plan.species:
                partition(report, scan.checked(plan, i, name), mapping, t, dt, grid, i, name)
            report["chunks"] += 1
            save()
    for item in report["inputs"]:
        verify(item)
    report["verified"] = matched(report)
    save()
    require(report["verified"], "Different threshold counts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    args = parser.parse_args()
    if args.output:
        locate(args.source.resolve(), args.output)
    else:
        print(check(args.source.resolve())[0]["diagnostics"])
