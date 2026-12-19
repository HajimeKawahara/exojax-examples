"""Check how well a new Gaussian observation can distinguish two fixed P8 spectra.

Freeze the injection and both endpoints from the original noisy fit. Each
pair supplies a separate two-point experiment. Neither fit is repeated.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import yaml

import replay_rce_p8_local_fits_2026_12_17 as fits
from replay_rce_p8_local_fits_2026_12_17 import ROOT, STUDY, require

NORMAL = NormalDist()
SEED = [20261219, 122, 1]
DRAWS = 32768
RECORD = STUDY/"carbon_contrast.json"
BLOCKS = "results/rce_p8_candidate_noise_2026_12_15.npz"


def contrast(delta, covariance, white, blocks):
    """Compare the projected likelihood ratio with the two full squared residuals."""
    factor = np.linalg.cholesky(covariance)
    v = np.linalg.solve(factor, delta)
    d = float(np.linalg.norm(v))
    require(d > 0 and np.isfinite(d), "Require distinct fixed spectra")
    critical = NORMAL.inv_cdf(.95)
    wrong = NORMAL.cdf(-d/2)
    both = max(0., .95-NORMAL.cdf(d-critical))
    direction = np.linalg.solve(covariance, delta)/d

    def counts(residual):
        # Signed toward the other spectrum from the true spectrum.
        z = residual@direction
        r = np.linalg.solve(factor, residual.T).T
        gain = np.sum(r*r, axis=1)-np.sum((r-v)**2, axis=1)
        require(np.max(abs(gain-(2*d*z-d*d))) < 1.e-9, "Different likelihood ratios")
        return dict(n=len(z), mistakes=int(np.sum(gain > 0)), covered=int(np.sum(z <= critical)),
                    both=int(np.sum((d-critical <= z) & (z <= critical))))

    # The second experiment has the other truth and the opposite signed direction.
    a, b = np.split(white@factor.T, 2)
    trials = [counts(a), counts(-b)]
    for run in trials:
        for name, probability in (("mistakes", wrong), ("covered", .95), ("both", both)):
            n = run["n"]
            require(abs(run[name]-n*probability) <= 6*np.sqrt(n*probability*(1-probability))+1,
                    "Gaussian control outside its simulation tolerance")
    return dict(distance=d, error=wrong, minimum_both=both, gaussian=trials,
                totality={k: counts(r) for k, r in blocks.items()})


def check(capture=False):
    require(fits.inspect(None)["recovery"] == [True, False], "Different original fits")
    contract = yaml.safe_load((STUDY/"inference.yaml").read_bytes())
    pins = {a["source"]: a["sha256"] for e in contract["evidence"] for a in e["artifacts"]}
    archive = {}

    def load(path):
        key, raw = str(path.relative_to(ROOT)), path.read_bytes()
        require(pins[key] == sha256(raw).hexdigest(), "Changed input "+key)
        if path != RECORD:
            archive[key] = pins[key]
        return json.loads(raw)

    bank, loss, fixed, eclipse = [load(STUDY/(s+".json")) for s in
                                  ("fit_replay", "recovery_loss", "fixed_noise", "candidate_noise")]
    sigma = np.array(bank["sigma"])
    signals = {tuple(v["point"]): np.array(v["signal"]) for v in bank["rows"]}
    truth = loss["truth"]
    injected = signals[tuple(truth)]
    require(truth == eclipse["truth"] and not eclipse["overlap"] and eclipse["draws"] == 1024
            and np.array_equal(injected, eclipse["injection"]) and np.array_equal(sigma, fixed["sigma"])
            and len(loss["tests"]) == 2, "Unmatched synthetic inputs")
    training = fixed["tests"]["totality"]["training"]
    basis = np.array(training["directions"])
    require(basis.shape == (121, 2) and np.allclose(basis.T@basis, np.eye(2), rtol=0, atol=1.e-12)
            and np.all(np.array(training["excess"]) >= 0), "Invalid fixed modes")
    diagonal = np.eye(121)
    common = diagonal+(basis*training["excess"])@basis.T
    blocks = {}
    archive[BLOCKS] = eclipse["archive"][BLOCKS]
    if capture:
        require(sha256((ROOT/BLOCKS).read_bytes()).hexdigest() == archive[BLOCKS], "Changed refits")
        with np.load(ROOT/BLOCKS) as data:
            for n in ("6", "26", "78"):
                blocks[n] = (data[n][:, 122:]-injected)/sigma
                require(blocks[n].shape == (1024, 121), "Missing eclipse residuals")
    for file in (__file__, fits.__file__):
        src = Path(file).resolve()
        archive[str(src.relative_to(ROOT))] = sha256(src.read_bytes()).hexdigest()
    white = np.random.default_rng(SEED).normal(size=(2*DRAWS, 121))
    cases = []
    for row in loss["tests"]:
        endpoint = row["point"]
        delta = (signals[tuple(endpoint)]-injected)/sigma
        cases.append(dict(endpoint=endpoint, separation=abs(endpoint[1]-truth[1]),
                          diagonal=contrast(delta, diagonal, white, blocks),
                          common=contrast(delta, common, white, blocks)))
    report = dict(schema="exojax.p8-carbon-contrast/1", archive=archive, seed=SEED, truth=truth,
                  cases=cases, visits=1, new_fits=0, calibration_adopted=False)
    if capture:
        with RECORD.open("x") as out:
            print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2), file=out)
    else:
        saved = load(RECORD)
        for expected, actual in zip(saved["cases"], cases, strict=True):
            for model in ("diagonal", "common"):
                for key in ("distance", "error", "minimum_both"):
                    require(abs(expected[model][key]-actual[model][key]) < 1.e-12, "Changed contrast")
                    expected[model][key] = actual[model][key]
                # Only the original visit archive can regenerate these counts.
                expected[model]["totality"] = {}
        require(saved == report, "Changed simulation")
    return [(model, row[model]["distance"], row[model]["error"], row[model]["minimum_both"])
            for row in cases for model in ("diagonal", "common")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true", help="Include timing refits from the original visit")
    print(check(parser.parse_args().capture))
