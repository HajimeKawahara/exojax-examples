"""Replay a single corrected P8 turn without physical solver inputs."""

import argparse
import json

import numpy as np

from replay_rce_p8_requests_2026_12_15 import ROOT, STUDY, digest, name, replay, require, reviewed, sources


REPORT = STUDY/"turning_path.json"
REQUESTS = STUDY/"requests_turning_path.json"


def capture(proof):
    """Translate all physical spectra by the same observed vector exactly once."""
    archive = {**sources(), name(REPORT): digest(REPORT), name(__file__): digest(__file__)}
    for key, sha in sources().items():
        require(proof["archive"][key] == sha, "Different integration code")
    plan, bank = proof["settings"], []
    for row in proof["measurements"]:
        file = ROOT/("results/rce_p8_"+row["tag"]+"_p7.npz")
        code = archive[name(file)] = digest(file)
        require(proof["archive"][name(file)] == code, "Changed nonlinear response")
        with np.load(file, allow_pickle=False) as z:
            require(np.array_equal(z["parameters"][0], row["parameters"]) and row["derivative_verified"]
                    and np.array_equal(z["sigma"], plan["sigma"]) and np.array_equal(z["observed"], plan["observed"])
                    and z["temperature_K"].shape == (5, 123), "Wrong request, response or grid")
            bank.append(dict(point=row["parameters"], residual=(z["prediction"][0]-z["observed"]).tolist(),
                             jacobian=z["spectral_jacobian"].tolist()))
    return dict(schema="exojax.physical-replay/1", archive=archive, case="turning_path", runs=[proof["run"]],
                responses=bank, settings=dict(plan, observed=[0.]*121), kernel_sha256=proof["kernel_sha256"],
                scope="Recorded requests from the single 122-layer transition. No new physical evaluations.")


def check(data, proof):
    require(proof["schema"] == "exojax.p8-turning-path/1" and proof["layers"] == 122
            and proof["status"] == "complete" and data["case"] == "turning_path"
            and data["archive"][name(REPORT)] == digest(REPORT)
            and data["archive"][name(__file__)] == digest(__file__)
            and data["settings"] == dict(proof["settings"], observed=[0.]*121)
            and data["runs"] == [proof["run"]]
            and [r["point"] for r in data["responses"]] == proof["run"]["visited"], "Wrong P8 experiment")
    # Reuse the one-tree verifier and compare all recorded events.
    return replay(dict(data, case="candidate_path"), proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    proof = reviewed(REPORT)
    data = capture(proof) if args.capture else reviewed(REQUESTS)
    counts = check(data, proof)
    if args.capture:
        with REQUESTS.open("x") as stream:
            print(json.dumps(dict(data, replay=counts), sort_keys=True, allow_nan=False), file=stream)
    else:
        require(counts == data["replay"], "Wrong replay counts")
    print(data["case"], counts)
