"""Check the compact exact-constant records from the widened line search."""

import argparse
import json
from pathlib import Path

import numpy as np

import classify_rce_p8_clip_2026_12_15 as scan
from measure_rce_p8_clip_2026_12_15 import ROOT, pin, read, require, validate, verify


def is_flat(row):
    return all(f == row["floor"] for line in row["f"] for f in line) and all(
        g == 0. for line in row["g"] for g in line)


def inspect(path):
    result, source = validate(path)
    base = read(scan.FIRST)
    require(result["repeated_prefix"] and pin(scan.__file__) in result["inputs"]
            and pin(scan.FIRST) in result["inputs"] and pin(path) != pin(scan.FIRST)
            and len(base["events"]) == 936, "Wrong repeat")
    selected = [e for e in base["events"] if not is_flat(e)]
    require([e for e in result["events"] if e["chunk"] < 73] == sorted(selected,
        key=lambda e: (e["chunk"], e["species"], e["row"], e["column"]))
        and not any(is_flat(e) for e in result["events"]), "Inconsistent classes")
    groups = result["constant_groups"]
    size = sum(g["count"] for g in groups)
    require(size+len(result["events"]) == result["wide_total"]
            and sum(g["count"] for g in groups if g["chunk"] < 73) == len(base["events"])-len(selected)
            and all(g["count"] > 0 and len(g["indices_sha256"]) == 64 and 0 <= g["chunk"] < 84
                    for g in groups), "Missing locations")
    layers = np.unique([r for g in groups for r in g["rows"]])
    with np.load(verify(source["measurements"])) as z:
        temp = z["temperature_K"][0, layers]
    # Read the temperature knots from the same merged grid for every affected species.
    manifest = verify(result["manifest"])
    spec = read(manifest)
    gap = np.inf
    for name in {g["species"] for g in groups}:
        line = spec["opacity"]["lbl"][name]
        meta = read(verify(spec["files"][line["metadata_asset"]]))
        file = Path(spec["files"][line["asset"]]["path"])
        # The physical scan verified the full merged and chunk archives.
        with np.load(file) as z:
            inverse = z["inverse_temperature_grid"]
        require(scan.stream._sha256_array(inverse) == meta["array_digests"]["inverse_temperature_grid"],
                "Changed temperature coordinates")
        knots = 1./inverse
        gap = min(gap, np.min(abs(temp[:, None]-knots)))
    require(gap > 2.e-8, "Flat interval touches a knot")
    archive = {str(verify(item).relative_to(ROOT)):item["sha256"]
               for item in [*result["inputs"], pin(__file__), pin(path)]}
    return dict(schema="exojax.clip-classes/1", archive=archive, widened=result["wide_total"],
                exact_constants=size, remaining=len(result["events"]), flat_rows=layers.tolist(),
                minimum_knot_distance_K=float(gap), repeated_prefix=len(base["events"]),
                covered=84, line_tables=result["verified_tables_sha256"],
                proof="At both pressure nodes the two endpoint values are the same floor and both slopes vanish. The Hermite basis sums to one for equal values. Every derivative of this constant cubic is zero.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = inspect(args.source)
    with args.output.open("x") as out:
        print(json.dumps(data, indent=2, allow_nan=False), file=out)
    print(data["widened"], data["exact_constants"], data["remaining"])
