"""Measure mixing on the short extension, even when it is too short to interpret."""

import argparse
import json
from pathlib import Path

import arviz as az
import numpy as np

import analyze_rce_p6_nuts_2026_12_15 as control


ROOT = control.ROOT
NAMES = ("log10_metallicity", "carbon_to_oxygen", "log_irradiation")


def finite(value):
    return float(value) if np.isfinite(value) else None


def diagnostics(runs, settings):
    chains, values = [], []
    for trace in runs:
        events = trace["events"]
        draws = [e for e in events if e["event"] == "draw"]
        warm = [e for e in events if e["event"] == "warmup"]
        control.require(trace["status"] == events[-1]["event"] == "complete"
                        and events[0]["event"] == "initial" and len(draws) == settings["draws"]
                        and len(warm) == settings["warmup"] and len(warm) in (0, 1)
                        and len(trace["visited"]) == events[-1]["evaluations"]
                        and events[-1]["counts"]["ACCEPTED"] == len(trace["visited"]), "Incomplete chain")
        x = np.array([r["theta"] for r in draws])
        energy = np.array([r["energy"] for r in draws])
        values.append(x)
        moved = np.any(np.diff(np.vstack((events[len(warm)]["theta"], x)), axis=0) != 0., axis=1)
        chains.append(dict(evaluations=len(trace["visited"]), movements=int(moved.sum()),
            unique_draws=len(np.unique(x, axis=0)), warmup_divergences=sum(int(e["diverging"]) for e in warm),
            divergences=sum(int(e["diverging"]) for e in draws),
            reached_cap=sum(int(e["steps"] == 2**settings["max_depth"]-1) for e in draws),
            mean_acceptance=float(np.mean([e["acceptance"] for e in draws])),
            bfmi=finite(az.bfmi(energy)[0]) if np.ptp(energy) else None))
    a = np.asarray(values)
    control.require(a.shape == (3, settings["draws"], 3) and a.shape[1] >= 4 and
                    np.isfinite(a).all(), "Insufficient chains")
    parameters = {}
    for k, name in enumerate(NAMES):
        x = a[:, :, k]
        parameters[name] = dict(rank_rhat=finite(az.rhat(x, method="rank")),
            bulk_ess=finite(az.ess(x, method="bulk")), tail_ess=finite(az.ess(x, method="tail")))
    return chains, parameters


def analyze(source, proof):
    data = json.loads(proof.read_text())
    controls = data["archive"]
    key = str(source.resolve().relative_to(ROOT))
    control.require(control.digest(source) == controls[key], "Changed chain")
    for f in (__file__, control.__file__, proof):
        p = Path(f).resolve()
        controls[str(p.relative_to(ROOT))] = control.digest(p)
    rows = list(map(json.loads, source.read_text().splitlines()))
    control.require(data["numerical_replay_passed"] and data["candidate_data"]
                    and data["prefix_identical"] and rows[-1]["event"] == "complete", "Unreviewed trajectory")
    stats, parameters = diagnostics(rows[-1]["runs"], rows[0]["settings"])
    control.require(len(stats) == len(data["trajectories"]), "Inconsistent chain count")
    for chain, events in zip(stats, data["trajectories"]):
        # Turning on the last permitted step does not imply forced termination.
        chain["depth_limited"] = sum(int(e["depth_limited"]) for e in events if e["phase"] == "draw")
        control.require(chain["depth_limited"] <= chain["reached_cap"], "Inconsistent depth")
    control.require(sum(s["evaluations"] for s in stats) == data["calls"]
                    and sum(s["movements"] for s in stats) == data["moving_draws"]
                    and sum(s["depth_limited"] for s in stats) == data["depth_limited_draws"],
                    "Independent trajectory summaries differ")
    data.update(chains=stats, parameters=parameters, arviz=az.__version__, numpy=np.__version__,
                qualification="Short numerical experiment. Split statistics and effective sizes are unstable.",
                posterior_established=False)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("proof", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = analyze(args.source, args.proof)
    with args.output.open("x") as stream:
        print(json.dumps(result, allow_nan=False, indent=2, sort_keys=True), file=stream)
    print(result["chains"], result["parameters"])
