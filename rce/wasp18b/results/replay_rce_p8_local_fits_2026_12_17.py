"""Recheck the four P8 synthetic fit histories with NumPy and saved spectra.

Only capture needs the local atmosphere archive. Replay uses a QR solve in
physical coordinates instead of the original scaled least squares step.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/"mceg/studies/wasp18b"


def require(valid, message):
    if not valid:
        raise ValueError(message)


def capture(fit):
    """Copy only the synthetic predictions, error scales and total derivatives."""
    archive, rows = {}, []
    for key, digest in sorted(fit["archive"].items()):
        if not (key.endswith("_p7.npz") and ("_pressure_2026_12_15_122_" in key or "_recovery_" in key)):
            continue
        require(sha256((ROOT/key).read_bytes()).hexdigest() == digest, "Changed atmosphere")
        archive[key] = digest
        with np.load(ROOT/key) as z:
            if not rows:
                sigma = z["sigma"]
            require(np.array_equal(z["sigma"], sigma), "Different errors")
            rows.append(dict(point=z["parameters"][0].tolist(), signal=z["prediction"][0].tolist(),
                             jac=z["spectral_jacobian"].tolist()))
    require(rows, "Missing physical measurements")
    return dict(rows=rows, sigma=sigma.tolist(), archive=archive)


def replay(fit, column, reference, data):
    """Check accepted unshortened steps and both precision tests on this record."""
    bank = {tuple(v["point"]): (np.array(v["signal"]), np.array(v["jac"])) for v in data["rows"]}
    truth, s = np.array(fit["truth"]), np.array(data["sigma"])
    target = {tuple(m["parameters"]) for m in fit["measurements"]}
    require(fit["status"] == "complete" and fit["layers"] == 122 and fit["seed"] == 20261014
            and fit["truth"] == reference["truth"] and set(bank) == target | {tuple(truth)}
            and len(bank) == len(data["rows"]) == len(target)+1
            and s.shape == (121,) and np.all(s > 0) and np.array_equal(s, column["sigma"])
            and all(f.shape == s.shape and j.shape == (121, 3) for f, j in bank.values()), "Different fit inputs")
    width = np.subtract(column["upper"], column["lower"])
    injected, jac = bank.pop(tuple(truth))
    noisy = injected + np.random.default_rng(fit["seed"]).normal(size=len(s))*s

    def check(point, y):
        f, j = point
        a, r = j/s[:, None], (f-y)/s
        q, t = np.linalg.qr(a)
        u = q.T@r
        require(np.linalg.matrix_rank(t) == 3, "Nonunique correction")
        return r@r, np.linalg.solve(t, -u), np.linalg.norm(u), np.linalg.norm(np.linalg.inv(t), axis=1)

    chi, _, score, scale = check((injected, jac), noisy)
    used, tests = set(), []
    for case, noise, y in zip(fit["tests"], ("none", "supplied"), (injected, noisy), strict=True):
        require(case["noise"] == noise and len(case["runs"]) == len(fit["starts"]) == 2, "Missing fit")
        estimates, passed = [], []
        for start, run in zip(fit["starts"], case["runs"], strict=True):
            require(run["status"] == "complete" and 1 <= len(run["history"]) <= 12, "Incomplete history")
            expected, best = start, np.inf
            for row in run["history"]:
                key = tuple(row["point"])
                value, step, norm, std = check(bank[key], y)
                part = np.max(abs(step/width))
                require(row["accepted"] and value < best and np.max(abs(np.subtract(key, expected))) < 1.e-10
                        and abs(value-row["chi_square"]) < 1.e-9 and abs(norm-row["predicted_norm"]) < 1.e-9
                        and abs(part-row["fraction"]) < 1.e-10 and np.max(abs(step-row["correction"])) < 1.e-10,
                        "Different descent history")
                require((norm <= .001 and part <= .0001) == (row is run["history"][-1]), "Changed stopping test")
                used.add(key)
                expected, best = key+step, value
            offset = abs(key-truth)
            within = bool(np.all(offset <= 3*std))
            require(list(key) == run["parameters"] and abs(best-run["chi_square"]) < 1.e-9
                    and np.max(abs(std-run["uncertainty"]["standard_deviation"])) < 1.e-9
                    and within == run["uncertainty"]["truth_within_3sigma"], "Changed local precision")
            estimates.append(key)
            passed.append(within if noise == "supplied" else np.max(offset/width) < .0001)
        spread = np.ptp(estimates, axis=0)/width
        require(np.max(abs(spread-case["spread"])) < 1.e-10, "Changed endpoint spread")
        tests.append(bool(all(passed) and np.max(spread) < .001))
        require(tests[-1] == case["passed"], "Changed recovery outcome")
    require(used == target and all(tests) == fit["passed"], "Unverified measurement or result")
    return dict(points=len(used), truth_chi_square=float(chi), truth_score=float(score**2),
                score_reference=reference["threshold"], truth_local_std=scale.tolist(), recovery=tests)


def inspect(output):
    contract = yaml.safe_load((STUDY/"inference.yaml").read_bytes())
    archive = {}

    def record(name):
        path = STUDY/(name+".json")
        key = str(path.relative_to(ROOT))
        pins = {a["sha256"] for e in contract["evidence"] for a in e["artifacts"] if a["source"] == key}
        raw = path.read_bytes()
        digest = sha256(raw).hexdigest()
        require(pins == {digest}, "Unreviewed source "+name)
        if name != "fit_replay":
            archive[key] = digest
        return json.loads(raw)

    fit, column, reference = record("local_recovery"), record("candidate_path")["settings"], record("score_noise")
    code = Path(__file__).resolve()
    archive[str(code.relative_to(ROOT))] = sha256(code.read_bytes()).hexdigest()
    data = capture(fit) if output else record("fit_replay")
    if not output:
        require(all(data["archive"][k] == v for k, v in archive.items()), "Changed replay sources")
    summary = replay(fit, column, reference, data)
    if output:
        data["archive"].update(archive)
        with output.open("x") as out:
            print(json.dumps(dict(data, summary=summary, schema="exojax.p8-fit-replay/1"), allow_nan=False), file=out)
    else:
        for key, value in summary.items():
            require(np.allclose(data["summary"][key], value, rtol=0., atol=1.e-9), "Changed "+key)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, help="Save a new replay from the original physical archive")
    print(inspect(parser.parse_args().capture))
