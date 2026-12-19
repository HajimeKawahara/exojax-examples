"""Replay exact physical NUTS requests on a CPU without the opacity tables.

The compact record retains each prediction minus the fixed observed depth
and the physical derivative of the prediction. Translating both prediction
and observation by the same constant leaves the Gaussian density unchanged.
Every request must match a recorded physical position in the original order.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import jax
import numpy as np
import numpyro
from numpyro.infer import hmc_util
import yaml

from exojax.atm import rce_device, rce_device_implicit
import likelihood
import nuts
import physical_nuts
import selection
import trajectory_audit


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/"mceg/studies/wasp18b"
SOURCES = (nuts, likelihood, physical_nuts, selection, trajectory_audit, rce_device, rce_device_implicit)
CASES = ("conditional", "fixed", "candidate_path")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def name(path):
    return str(Path(path).resolve().relative_to(ROOT))


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def reviewed(path):
    contract = yaml.safe_load((STUDY/"inference.yaml").read_bytes())
    pins = {v["sha256"] for item in contract["evidence"] for v in item["artifacts"]
            if v["source"] == name(path)}
    content = path.read_bytes()
    require(pins == {sha256(content).hexdigest()}, "Missing or inconsistent study pin for "+name(path))
    return json.loads(content)


def sources():
    return {name(k): digest(k) for k in (__file__, *(m.__file__ for m in SOURCES))}


def capture(case):
    """Export only completed, independently reviewed measurements."""
    path = STUDY/(case+".json")
    proof = reviewed(path)
    archive = {**sources(), name(path): digest(path)}
    for code in SOURCES[:5]:
        require(proof["archive"][name(code.__file__)] == digest(code.__file__), "Sampler changed")

    def source(path):
        expected = proof["archive"][name(path)]
        require(digest(path) == expected, "Incorrect physical measurements")
        archive[name(path)] = expected
        return path

    rows = []
    if case == "candidate_path":
        settings, runs = proof["settings"], [proof["run"]]
        for i, measurement in enumerate(proof["measurements"]):
            prefix = "rce_p8_candidate_path_2026_12_15_"+str(proof["layers"])+"_"+str(i)
            with np.load(source(ROOT/"results"/(prefix+"_p7.npz")), allow_pickle=False) as z:
                require(measurement["derivative_verified"] and np.array_equal(z["sigma"], settings["sigma"])
                        and np.array_equal(z["observed"], settings["observed"])
                        and np.array_equal(z["parameters"][0], measurement["parameters"]), "Different leaf")
                rows.append((z["parameters"][0], z["prediction"][0], z["spectral_jacobian"]))
    else:
        raw = source(ROOT/f"results/rce_p7_{case}_2026_12_15.jsonl")
        events = list(map(json.loads, raw.read_text().splitlines()))
        settings, runs = events[0]["settings"], events[-1]["runs"]
        require(proof["candidate_data"] and proof["numerical_replay_passed"] and events[-1]["event"] == "complete"
                and {k: v for k, v in settings.items() if k != "observed"} == proof["settings"], "Invalid path")
        rows = [(p, f, j) for e in events if e["event"] == "resolved"
                for p, f, j in zip(e["points"], e["prediction"], e["response"], strict=True)]
        require([p for p, _, _ in rows] == [r["parameters"] for r in proof["states"]], "Unmatched states")
    observed = np.array(settings["observed"])
    require(observed.shape == (121,) and np.isfinite(observed).all(), "Incomplete measurement")
    bank = [dict(point=list(x), residual=(f-observed).tolist(), jacobian=np.asarray(j).tolist()) for x, f, j in rows]
    return dict(schema="exojax.physical-replay/1", archive=archive, case=case, runs=runs, responses=bank,
                settings=dict(settings, observed=np.zeros_like(observed).tolist()),
                scope="Exact replay of recorded positions only. No new physical evaluations or samples.",
                kernel_sha256=proof["kernel_sha256"])


def replay(data, proof):
    require(jax.config.x64_enabled and jax.default_backend() == "cpu" and numpyro.__version__ == "0.19.0",
            "Use the original float64 CPU sampler")
    require(data["schema"] == "exojax.physical-replay/1"
            and data["kernel_sha256"] == proof["kernel_sha256"] == digest(hmc_util.__file__)
            and all(data["archive"][k] == v for k, v in sources().items()), "Changed sampler")
    plan = data["settings"]
    options = {key: plan[key] for key in ("warmup", "draws", "step_size", "target_accept", "max_depth", "inverse_mass")}
    records = data["responses"]
    bank = {tuple(r["point"]): (np.array(r["residual"]), np.array(r["jacobian"])) for r in records}
    require(len(records) == len(bank) and not any(plan["observed"]), "Changed response list or translation")
    requested, transitions = set(), 0
    for i, (expected, start, seed) in enumerate(zip(data["runs"], plan["starts"], plan["seeds"], strict=True)):
        visited = []

        def provider(point):
            key = tuple(point)
            require(key in bank and len(visited) < len(expected["visited"])
                    and np.array_equal(point, expected["visited"][len(visited)]), "Unrecorded physical request")
            visited.append(key)
            return bank[key]

        result = physical_nuts.trajectory(provider, plan["observed"], plan["sigma"], np.array(plan["lower"]),
            np.array(plan["upper"]), np.array(start), seed=seed, **options)
        require(result == expected and result["status"] == "complete", "Changed NUTS events")
        trees = trajectory_audit.check(plan, i, result, bank)
        selected = selection.check(plan, i, result, bank)
        if data["case"] == "candidate_path":
            require(trees == [proof["tree"]] and selected == proof["selection"], "Changed candidate tree")
        else:
            require(trees == proof["trajectories"][i] and selected == proof["selection"][i], "Changed P7 trees")
        requested.update(visited)
        transitions += len(trees)
    require(requested and requested == set(bank), "Unused response")
    return dict(positions=len(bank), transitions=transitions, streams=len(data["runs"]), exact_events=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--capture", action="store_true", help="Build a new record from the full local archive")
    args = parser.parse_args()
    file = STUDY/("requests_"+args.case+".json")
    data = capture(args.case) if args.capture else reviewed(file)
    report = STUDY/(args.case+".json")
    require(data["case"] == args.case and data["archive"][name(report)] == digest(report), "Wrong measurement")
    result = replay(data, reviewed(report))
    if args.capture:
        with file.open("x") as stream:
            print(json.dumps(dict(data, replay=result), sort_keys=True, allow_nan=False), file=stream)
    else:
        require(result == data["replay"], "Different replay counts")
    print(args.case, result)
