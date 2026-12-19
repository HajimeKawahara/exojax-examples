"""Test the current sampler against the unchanged P7 and P8 CPU records."""

import argparse

import jax
import numpy as np
import numpyro
from numpyro.infer import hmc_util
import yaml

import pilot
from replay_rce_p7_logits_2026_12_16 import inspect
from replay_rce_p8_requests_2026_12_15 import STUDY, digest, require, reviewed, sources


CASES = ("conditional", "fixed", "extended", "fixed_6", "fixed_8", "fixed_10",
         "candidate_path", "turning_path", "continued_turn")


def replay(case):
    """Check exact events and independently reconstruct each tree in logit coordinates."""
    data = reviewed(STUDY / f"requests_{case}.json")
    require(jax.config.x64_enabled and jax.default_backend() == "cpu" and numpyro.__version__ == "0.19.0"
            and data["kernel_sha256"] == digest(hmc_util.__file__), "Use the original float64 CPU kernel")
    current = yaml.safe_load((STUDY / "models.yaml").read_bytes())["files"]
    for path, actual in sources().items():
        expected = current[path]["sha256"] if path in current else data["archive"][path]
        require(actual == expected, "Changed source: " + path)
    plan = data["settings"]
    bank = {tuple(r["point"]): (np.array(r["residual"]), np.array(r["jacobian"])) for r in data["responses"]}
    visited = {tuple(p) for run in data["runs"] for p in run["visited"]}
    require(data["case"] == case and visited == bank.keys() and len(bank) == len(data["responses"]) > 0,
            "Wrong set of measured positions")
    transitions = 0
    for index, run in enumerate(data["runs"]):
        trees, _, _ = inspect(plan, index, run, bank)
        transitions += len(trees)
    result = dict(positions=len(bank), transitions=transitions, exact_events=True)
    require(all(data["replay"][k] == v for k, v in result.items()), "Changed replay counts")
    if case == "continued_turn":
        probe = reviewed(STUDY / "next_request.json")
        prior, = data["runs"]
        expected = dict(status="pending", requested=probe["requested"], visited=prior["visited"],
                        events=prior["events"][:-1])
        longer = dict(plan, draws=plan["draws"] + 1)
        require(pilot.advance(longer, bank, 0) == expected, "Changed next request")
        near = np.nextafter(probe["requested"], plan["upper"])
        require(tuple(near) not in bank, "Nearby control must be unmeasured")
        bank[tuple(near)] = bank[tuple(prior["events"][-2]["theta"])]
        require(pilot.advance(longer, bank, 0) == expected, "Nearby response reused")
        result["pending"] = probe["requested"]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", choices=CASES)
    selected = parser.parse_args().case
    for case in (selected,) if selected else CASES:
        print(case, replay(case))
