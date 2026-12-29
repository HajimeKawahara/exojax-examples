"""Check the two 510 K Three comparisons across starts and grids."""
import csv
import json
import os
from pathlib import Path


U = Path("work/unified")
GRIDS = ("uDenseGrid", "uDenseFine", "uDenseHigh")
FAMILIES = {"prescribed": ("uRobustWeak", "uShortStartAll"),
            "balanced": ("uWeakInventoryAll", "uSulfurDepthAll")}
FREE = "uScaleRefits/noiseThree-fullCS2+loss285+limited_510"


def read(job, stem):
    return json.loads((U/job/(stem+".json")).read_text())


def reference(job):
    with (U/job/"candidates.csv").open() as f:
        table = {r["key"]: r for r in csv.DictReader(f)}
    for keys, pair in read(job, "pairs").items():
        if pair["law"] == "Three" and pair["contrast"] == 30.:
            members = keys.split()
            for k in members:
                r = table[k]
                assert r["eligible"] == "True" and float(r["temperature"]) == 510
                assert float(r["tail"]) > .05 and float(r["rise"]) <= 3.
            return {k: float(table[k]["q"]) for k in members}, pair
    raise ValueError("No eligible 30 ppb pair in "+job)


def grid_check(grid, members, ranks_job=None):
    results = read(grid+"Check", "checks")
    ranks = read(ranks_job or grid+"Ranks", "combined")
    base = results["points"][FREE]["fixed"]["total"]
    tails = {}
    q = {}
    for k in members:
        p = results["points"][k]
        assert p["fixed"]["df"] == 3367
        q[k] = p["fixed"]["total"]
        if grid == GRIDS[0]:
            assert abs(members[k]-q[k]) < 1.e-6
        tail = [p["line"]["joint"], p["line"]["maximum"]]
        tail.extend(p["paired"][s]["maximum"]["tail"] for s in ("both", "sum"))
        for mode in ("fixed", "local"):
            j, label = k.split("/")
            a = ranks[f"{j}:{grid}/{label[:-4]}/{mode}"]
            assert a["key"] == label and a["n"] >= 60000
            if mode == "fixed":
                assert abs(a["line_tail"]-p["line"]["joint"]) < 1.e-8
            tail.extend([a["p"], a["line_tail"]])
            tail.extend(a["marginal"][s] for s in ("peak", "both", "sum"))
        tails[k] = min(tail) if p["fixed"]["ok"] else 0.
    pair, = [v for k, v in results["pairs"].items() if set(k.split()) == members.keys()]
    visits = {s: pair["tests"][s]["visits"] for s in ("full", "columns", "bin_only")}
    return dict(q=q, rise=max(q.values())-base, minimum=tails,
                power=pair["power_with_constraints"], repeats=visits)


def main():
    out = Path(os.environ["MCEG_RESULT"])
    report = {}
    for name, (first, other) in FAMILIES.items():
        q, pair = reference(first)
        shifted, check = reference(other)
        costs = lambda rows: {k.split("/")[1]: v for k, v in rows.items()}
        assert costs(q).keys() == costs(shifted).keys()
        change = max(abs(v-costs(shifted)[k]) for k, v in costs(q).items())
        grids = {g: grid_check(g, q) for g in GRIDS}
        assert abs(grids[GRIDS[0]]["power"]-pair["fit"]["power_with_constraints"]) < 1.e-7
        limit = all(v["rise"] <= 3. and min(v["minimum"].values()) > .05 and
                    v["power"] < .8 for v in grids.values())
        report[name] = dict(grids=grids, start_q_change=change, start_power=check["fit"]["power_with_constraints"],
                            passes_grid_screen=limit)
    out.with_name("screen.json").write_text(json.dumps(report, indent=2)+"\n")
    out.write_text(json.dumps(dict(summary="Resolution and start checks at 510 K. "
        "Dense projections use the original tangent. Review convergence separately.")))


if __name__ == "__main__":
    main()
