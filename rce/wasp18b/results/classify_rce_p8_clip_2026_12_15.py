"""Repeat all line checks, separating exact constant cubics from nonflat ones.

At a constant Hermite interval with both endpoint values at the floor and
both slopes zero, the derivative is identically zero. Record these widened
candidates in groups while preserving every original threshold count.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import numpy as np

import read_rce_p8_clip_2026_12_15 as reader
from read_rce_p8_clip_2026_12_15 import ROOT, pin, require, scan, stream, verify
from locate_rce_p8_clip_2026_12_15 import model, read


FIRST = ROOT/"results/rce_p8_clip_2026_12_15_bound_b1.json"


def constant(table, mapping, k, ids):
    rows, cols = ids.T
    inv, f, g, floor = table
    j = np.asarray(k)[rows]
    same = np.ones(len(ids), dtype=bool)
    for values, target in ((f, float(floor)), (g, 0.)):
        data = np.asarray(values)
        for p in mapping[:2]:
            for t in (j, j+1):
                same &= data[p[rows], t, cols] == target
    return same


def locate(source, output):
    start = monotonic()
    first = read(FIRST)
    require(pin(FIRST)["sha256"] == "89b035fb29dfac0d2d0c1c9e53d672a80ef1d3c6209f07f7d0e81698919505f9"
            and first["chunks"] == 73 and first["source"] == pin(source)
            and pin(FIRST.with_suffix(".log"))["sha256"] ==
            "5d136c5ac3adfc4ddfa0e80003c03cc5fd7b0753c5936cea674998a1a5eb891c", "Changed first scan")
    report = dict(first, schema="exojax.p8-clip-locator/2", near=0, split=[0]*3, events=[], chunks=0,
                  constant_groups=[], verified=False, repeated_prefix=False, wide_total=0)
    report["inputs"].extend(map(pin, [__file__, FIRST, FIRST.with_suffix(".log"), reader.__file__,
        reader.FIRST, reader.FIRST.with_suffix(".log"), ROOT/"results/diagnose_rce_wasp18b_p8_initialization.py"]))
    for item in report["inputs"]:
        verify(item)
    root = read(verify(report["root"]))
    with np.load(verify(read(source)["measurements"])) as z:
        t = z["temperature_K"][0, :-1]
        x, dt = np.log(t), z["temperature_response"][:-1]/t[:, None]
    with output.open("x"):
        pass

    def save(index):
        report["seconds"] = monotonic()-start
        output.write_text(json.dumps(report, allow_nan=False))
        print(round(report["seconds"], 1), index, report["chunks"], report["near"], report["split"],
              len(report["events"]), report["wide_total"], flush=True)
        require(report["seconds"] < 20000., "Clip measurement budget")

    save("open")
    manifest, plan = reader.load(report)
    mapping = stream.pressure_interpolation(plan.source_pressure, np.array(root["pressure_nodes_bar"])[:-1])
    require(manifest == first["manifest"] and sha256(json.dumps(plan.provenance["file_sha256"],
            sort_keys=True).encode()).hexdigest() == first["verified_tables_sha256"], "Different line plan")
    prefix, flags, count, wide = [], np.zeros(3, int), 0, 0
    with model.accepted_coefficient_reader(SimpleNamespace(resolved_stream=plan), report):
        for i in [*range(72, 84), *range(72)]:
            for name in plan.species:
                table = scan.checked(plan, i, name)
                near, split, broad, valid, k = scan.examine(x, dt, table, mapping)
                require(bool(valid), "Invalid line table")
                report["near"] += int(near)
                report["split"] = (np.asarray(report["split"])+np.asarray(split)).tolist()
                ids = np.argwhere(np.asarray(broad))
                report["wide_total"] += len(ids)
                if i < 73:
                    count += int(near)
                    flags += np.array(split)
                    wide += len(ids)
                    for r, w in ids:
                        event = scan.detail(table, plan.grids[i], mapping, r, w, int(k[r]), x, dt)
                        prefix.append(dict(event, chunk=i, species=name))
                if len(ids):
                    flat = constant(table, mapping, k, ids)
                    if any(flat):
                        ix = ids[flat]
                        report["constant_groups"].append(dict(chunk=i, species=name, count=len(ix),
                            rows=np.unique(ix[:, 0]).tolist(), indices_sha256=sha256(ix.tobytes()).hexdigest()))
                    for r, w in ids[~flat]:
                        event = scan.detail(table, plan.grids[i], mapping, r, w, int(k[r]), x, dt)
                        report["events"].append(dict(event, chunk=i, species=name))
                del table
            report["chunks"] += 1
            save(i)
    key = lambda e: (e["chunk"], e["species"], e["row"], e["column"])
    require(count == first["near"] and flags.tolist() == first["split"] and wide == len(first["events"])
            and sorted(prefix, key=key) == sorted(first["events"], key=key), "Changed 73-chunk control")
    require(report["wide_total"] == len(report["events"])+sum(v["count"] for v in report["constant_groups"])
            and report["coefficient_compatibility"]["reads"] == 672 and
            report["coefficient_compatibility"]["restored"], "Incomplete partition")
    report["events"].sort(key=key)
    report.update(repeated_prefix=True, verified=True)
    save("verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    locate(args.source.resolve(), args.output)
