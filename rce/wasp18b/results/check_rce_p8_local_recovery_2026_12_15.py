"""Check two local P8 fits using only certified physical measurements.

A missing spectrum suspends the fit. The physical driver and its checks
are the same as for the 122-layer candidate tree.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import check_rce_p8_local_path_2026_12_15 as local
from check_rce_p8_local_path_2026_12_15 import N, ROOT, grid, matched, path, pin, read, require, verify
import rce_synthetic_retrieval as synthetic
import recovery


STUDY = ROOT/"mceg/studies/wasp18b"
SEED = 20261014


def fit(start, y, sigma, bounds, truth, bank):
    """Gauss-Newton with actual descent checks and a fixed interior stencil."""
    lo, hi = bounds
    width = hi-lo
    p, history = start.copy(), []
    best = np.inf
    for _ in range(12):
        require(np.all((lo+1.e-5 <= p) & (p <= hi-1.e-5)), "Probe outside the prior")
        if tuple(p) not in bank:
            return dict(status="pending", requested=p.tolist(), history=history)
        f, j = bank[tuple(p)]
        a, r = j/sigma[:, None], (f-y)/sigma
        chi = float(r@r)
        require(np.isfinite(chi) and np.isfinite(a).all(), "Invalid spectrum or response")
        row = dict(point=p.tolist(), chi_square=chi, accepted=chi < best)
        history.append(row)
        if chi >= best:
            p = .5*(p+previous)
            continue
        previous, best = p, chi
        step, _, rank, _ = np.linalg.lstsq(a*width, -r, rcond=1.e-10)
        require(rank == 3, "Singular local fit")
        correction = step*width
        predicted = float(np.linalg.norm(a@correction))
        fraction = float(np.max(abs(step)))
        row.update(correction=correction.tolist(), predicted_norm=predicted, fraction=fraction)
        if predicted <= .001 and fraction <= 1.e-4:
            check = synthetic._uncertainty(a, p, truth, lo, hi)
            require(check["rank"] == 3, "Unverified rank")
            # The projected residual gives the same local improvement without a normal equation.
            q, _ = np.linalg.qr(a)
            require(abs(np.linalg.norm(q.T@r)-predicted) < 1.e-8, "Inconsistent projected residual")
            return dict(status="complete", parameters=p.tolist(), history=history, uncertainty=check,
                        offset=float(np.max(abs((p-truth)/width))), chi_square=chi)
        while np.any((p+correction < lo+1.e-5) | (p+correction > hi-1.e-5)):
            correction *= .5
            require(np.any(p+correction != p), "No feasible step")
        p = p+correction
    raise ValueError("Recovery did not reach the local tolerance")


def observations(injected, sigma):
    noise = np.random.default_rng(SEED).normal(size=sigma.size)*sigma
    return (("none", injected), ("supplied", injected+noise))


def check_slopes(data, injected):
    p, f, j, s = (data[k] for k in ("parameters", "prediction", "spectral_jacobian", "sigma"))
    d, steps = grid.DIRECTION, grid.dense.STEPS
    expected = [p[0], *[p[0]+sign*h*d for h in steps for sign in (-1, 1)]]
    require(np.array_equal(p, expected) and f.shape == (5, 121) and j.shape == (121, 3), "Changed probes")
    checks = []
    for name, y in observations(injected, s):
        r = (f-y)/s
        slope = float(r[0]@((j@d)/s))
        for i, h in enumerate(steps):
            left, right = r[2*i+1:2*i+3]
            fd = float((right-left)@(right+left)/(4*h))
            error = abs(fd-slope)/(.005+.005*abs(slope))
            require(error <= 1., "Unverified recovery score")
            checks.append(dict(noise=name, step=h, measured=fd, predicted=slope, error=error))
    return checks


def requests(truth, injected, sigma, bounds, bank):
    """The two starts have opposite offsets on all three physical axes."""
    require(truth.shape == (3,) and injected.shape == sigma.shape == (121,)
            and np.all(np.isfinite(sigma) & (sigma > 0.)) and np.isfinite(injected).all(), "Invalid injection")
    starts = recovery.design(truth, *bounds)[:2]
    tests = []
    for name, y in observations(injected, sigma):
        runs = []
        for start in starts:
            result = fit(start, y, sigma, bounds, truth, bank)
            if result["status"] == "pending":
                return dict(**result, test="local recovery", noise=name, start=start.tolist(), seed=SEED)
            runs.append(result)
        spread = np.ptp([r["parameters"] for r in runs], axis=0)/(bounds[1]-bounds[0])
        recovered = all(r["offset"] < 1.e-4 if name == "none" else r["uncertainty"]["truth_within_3sigma"]
                        for r in runs)
        tests.append(dict(noise=name, runs=runs, spread=spread.tolist(),
                          passed=bool(recovered and np.max(spread) < 1.e-3)))
    used = {tuple(step["point"]) for c in tests for r in c["runs"] for step in r["history"]}
    require(used == bank.keys(), "Unaccounted measurements")
    return dict(status="complete", truth=truth.tolist(), starts=starts.tolist(), seed=SEED,
                tests=tests, passed=all(t["passed"] for t in tests))


def advance(mode, count):
    checks = path.checks
    archive, bank, reports = {}, {}, []

    def register(item):
        f = Path(item["path"])
        key = str(f.relative_to(ROOT))
        if key not in archive:
            verify(item)
            archive[key] = item["sha256"]
        require(archive[key] == item["sha256"], "Conflicting source")
        return f

    def source(name):
        d = read(register(pin(STUDY/(name+".json"))))
        for k, v in d["archive"].items():
            register(dict(path=str(ROOT/k), sha256=v))
        return d

    for f in (__file__, synthetic.__file__, recovery.__file__, *local.FILES):
        register(pin(f))
    series, energy = source("candidate_grids"), source("candidate_energy")
    require(series["all_responses_verified"] and energy["evidence_audit_passed"]
            and energy["layers"] == N and series["model"] == energy["model"], "Missing physical reference")
    a = path.trial.anchor(N)
    bounds = tuple(np.array(a.config[k]) for k in ("prior_lower", "prior_upper"))
    prefix = "results/rce_p8_"+local.restarted.tag(N)
    with np.load(register(dict(path=str(ROOT/(prefix+"_p7.npz")), sha256=archive[prefix+"_p7.npz"]))) as data:
        require(np.array_equal(data["parameters"][0], a.p) and np.array_equal(data["sigma"], a.sigma)
                and np.array_equal(data["observed"], a.observed), "Changed reference")
        injected = data["prediction"][0]
    root_input = prefix+"_p7_root.json"
    mask = read(register(dict(path=ROOT/root_input, sha256=archive[root_input])))["points"][0]["mask"]

    for i in range(count+1):
        state = requests(a.p, injected, a.sigma, bounds, bank)
        if state["status"] == "complete":
            require(i == count, "Extra measurement")
            return dict(schema="exojax.p8-local-recovery/1", archive=archive, measurements=reports,
                        model=series["model"], layers=N, full_recovery_verified=False,
                        scope="Two local starts and one fixed noise draw on the corrected candidate column.", **state)
        b = path.point(N, state["requested"])
        name = f"recovery_2026_12_15_{N}_{i}"
        stem = "results/rce_p8_"+name
        history = [dict(path=str(ROOT/k), sha256=v) for k, v in sorted(archive.items())]
        expected = path.request(b, state, history)

        def controls(item, file):
            test = matched.controls(item, file)
            test["inputs"] = path.trial.checked.setup.unique_inputs([*test["inputs"], *history])
            return test

        driver = SimpleNamespace(anchor=lambda: b, request=lambda _: expected, controls=controls,
            checked=path.trial.checked, configured=local.configured, audit=matched.audit,
            grid=grid, __file__=local.__file__)
        with patch.multiple(checks, TAG=name, PREFIX=stem, trial=driver):
            if i == count:
                require(mode != "review", "Unfinished fit")
                return checks.prepare() if mode == "prepare" else state
            request = ROOT/(stem+"_p7_request.json")
            require(read(request) == expected, "Different requested position")
            # Reuse earlier audits while scheduling. The final review repeats
            # every audit and matches it to the one used to request the next fit.
            receipt = ROOT/(stem+"_verified.json")
            if receipt.exists():
                result = read(register(pin(receipt)))
                if mode == "review":
                    require(result == checks.review(), "Changed independent audit")
            else:
                require(i+1 == count and mode != "review", "Missing independent audit")
                result = checks.review()
                if mode == "prepare":
                    with receipt.open("x") as file:
                        print(json.dumps(result, sort_keys=True, allow_nan=False), file=file)
                    register(pin(receipt))
        for k, v in result["archive"].items():
            register(dict(path=str(ROOT/k), sha256=v))
        root = read(ROOT/(stem+"_p7_root.json"))
        spectrum = read(ROOT/(stem+"_p7.json"))
        require(root["request"] == spectrum["request"] == pin(request) and result["derivative_verified"]
                and root["layers"] == spectrum["layers"] == N and root["fixed_parameters"] == b.p.tolist()
                and result["model"] == expected["model"] and root["points"][0]["mask"] == mask
                and result["root_checks"]["same_local_mask"], "Changed atmosphere or uncertified response")
        with np.load(register(spectrum["measurements"])) as data:
            require(np.array_equal(data["parameters"][0], b.p) and np.array_equal(data["sigma"], a.sigma)
                    and np.array_equal(data["observed"], a.observed) and tuple(b.p) not in bank, "Incorrect input")
            slopes = check_slopes(data, injected)
            bank[tuple(b.p)] = data["prediction"][0], data["spectral_jacobian"]
        reports.append(dict(parameters=b.p.tolist(), model=result["model"], slopes=slopes, root=result["root_checks"],
                            spectrum=result["resolved_checks"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "prepare", "review"))
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    require(0 <= args.count <= 48 and (not args.output or args.mode == "review"), "Invalid measurement count")
    report = advance(args.mode, args.count)
    if args.output:
        with args.output.open("x") as file:
            print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=file)
    print({k: v for k, v in report.items() if k in ("prepared", "tag", "status", "requested", "passed")})
