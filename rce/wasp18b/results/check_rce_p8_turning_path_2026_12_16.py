"""Test the validated depth and step on one nonlinear P8 trajectory.

Reuse the exact measured starting leaf from the shallow trial. Every
other request needs its own audited atmospheric and spectral response.
Counting starts at zero additional measurements.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import numpyro
from numpyro.infer import hmc_util

import check_rce_p8_candidate_scores_2026_12_15 as scores
import retry_rce_p8_local_recovery_2026_12_16 as retry
from check_rce_p8_local_path_2026_12_15 import N, ROOT, matched, path, pin, read, require, verify
from replay_rce_p8_requests_2026_12_15 import STUDY, reviewed, sources

local = retry.fit.local
PREFIX = "turning_path_2026_12_16_122_"
START = "candidate_path_2026_12_15_122_0"
SCOPE = "One fixed P8 tree at the corrected 122-layer candidate with independent errors."


def initial():
    pilot = reviewed(STUDY/"candidate_path.json")
    metric = reviewed(STUDY/"candidate_metric.json")
    control = metric["tests"]["diagonal"]
    shallow, deep = control["candidates"]
    plan = path.settings(path.trial.anchor(N))
    require(pilot["layers"] == N and pilot["settings"] == plan and pilot["tree"]["depth_limited"]
            and pilot["kernel_sha256"] == pin(hmc_util.__file__)["sha256"]
            and pilot["numpyro"] == numpyro.__version__ == "0.19.0"
            and control["validation"] and control["transferred"] and control["draws"] == 1000
            and control["matrices"]["covariance"] == plan["inverse_mass"]
            and reviewed(STUDY/"candidate_scores.json")["passed"]
            and (shallow["depth"], shallow["step"]) == (plan["max_depth"], plan["step_size"])
            and not shallow["stable"] and deep["stable"] and not deep["divergences"] and not deep["limited"]
            and (deep["depth"], deep["step"], deep["method"]) == (8, .48, "covariance"),
            "Unverified proposal or physical target")
    return pilot, metric, dict(plan, max_depth=deep["depth"], step_size=deep["step"])


def receipt(tag, data=None):
    # Verify the layer count from the actual nodes, masks and independent records.
    with patch.object(retry, "SCHEMA", "exojax.p8-turning-response/1"):
        return dict(retry.response(tag, path.checks.review() if data is None else data), scope=SCOPE)


def advance(mode, count, repeats=()):
    pilot, metric, plan = initial()
    archive, interruptions, stops = {}, {}, []
    measured, reports = [], []
    repeated = Counter(repeats)
    require(0 <= count < 2**plan["max_depth"] and all(0 <= i <= count for i in repeated),
            "Invalid measurement or retry count")

    def register(item):
        key, value = str(Path(item["path"]).relative_to(ROOT)), item["sha256"]
        if key not in archive:
            verify(item)
        require(archive.setdefault(key, value) == value, "Changed measurement")
        return ROOT/key

    def include(items):
        for key, value in items.items():
            register(dict(path=ROOT/key, sha256=value))

    def append(tag, report):
        key = retry.BASE+tag+"_p7.npz"
        with np.load(register(dict(path=ROOT/key, sha256=archive[key]))) as data:
            p, f, j = (data[k] for k in ("parameters", "prediction", "spectral_jacobian"))
            require(np.array_equal(p[0], report["parameters"]) and report["derivative_verified"]
                    and report["root"]["passed"] and report["root"]["same_local_mask"]
                    and not report["active"] and np.array_equal(data["observed"], plan["observed"])
                    and np.array_equal(data["sigma"], plan["sigma"]), "Unverified leaf or active set change")
            score = scores.score(p, f, j, data["observed"], data["sigma"],
                                 np.array(plan["lower"]), np.array(plan["upper"]), np.eye(121))
            require(score["passed"], "Unverified leaf score")
            measured.append((p[0], f[0], j))
            reports.append(dict(report, tag=tag, score=score))

    for source in (__file__, retry.__file__, scores.__file__, scores.correlated.__file__,
                   scores.linear_control.__file__, STUDY/"candidate_path.json", STUDY/"candidate_metric.json",
                   STUDY/"candidate_scores.json"):
        register(pin(source))
    include(pilot["archive"])
    include(metric["archive"])
    include(sources())
    append(START, pilot["measurements"][0])
    for i in range(count+1):
        state = path.replay(plan, measured)
        if state["status"] == "complete":
            require(i == count and not repeated[i], "Extra measurement")
            tree, choice = path.verify_tree(plan, measured, state)
            include(interruptions)
            return dict(schema="exojax.p8-turning-path/1", status="complete", archive=archive, layers=N,
                        settings=plan, run=state, tree=tree, selection=choice, measurements=reports,
                        stops=stops, numpyro=numpyro.__version__, kernel_sha256=pilot["kernel_sha256"], scope=SCOPE,
                        posterior_validated=False, hmc_ready=False)

        state.update(test="turning path", max_depth=plan["max_depth"], step_size=plan["step_size"])
        if mode == "plan" and i == count:
            return state
        a = path.point(N, state["requested"])
        history = [dict(path=str(ROOT/key), sha256=v) for key, v in sorted(archive.items())]
        expected = path.request(a, state, history)
        tag = PREFIX+str(i)
        for _ in range(repeated[i]):
            stops.append(retry.interrupted(tag, interruptions))
            tag += "_retry"
        stem = retry.BASE+tag

        def controls(item, source):
            result = matched.controls(item, source)
            result["inputs"] = path.trial.checked.setup.unique_inputs([*result["inputs"], *history])
            return result

        driver = SimpleNamespace(anchor=lambda: a, request=lambda _: expected, controls=controls,
            checked=path.trial.checked, configured=local.configured, grid=path.grid,
            audit=matched.audit, __file__=local.__file__)
        with patch.multiple(path.checks, TAG=tag, PREFIX=stem, trial=driver):
            if i == count:
                require(mode == "prepare", "Pending physical request")
                result = path.checks.prepare()
                for stop in stops:
                    retry.compare(stop["tag"])
                return dict(result, stops=stops)
            require(read(ROOT/(stem+"_p7_request.json")) == expected, "Changed physical request")
            cache = ROOT/(stem+"_verified.json")
            if not cache.exists():
                require(mode == "prepare" and i+1 == count, "Missing audit")
                audited = json.dumps(receipt(tag), allow_nan=False, sort_keys=True)
                with cache.open("x") as stream:
                    print(audited, file=stream)
            result = read(register(pin(cache)))
            require(result == receipt(tag, None if mode == "review" else result), "Changed response audit")
        for stop in stops:
            retry.compare(stop["tag"])
        include(result["archive"])
        require(result["model"] == expected["model"] and result["layers"] == N
                and result["parameters"] == a.p.tolist(), "Changed atmospheric inputs")
        root = read(ROOT/(stem+"_p7_root.json"))
        append(tag, dict(parameters=result["parameters"], model=result["model"],
                         active=np.flatnonzero(root["points"][0]["mask"]).tolist(),
                         derivative_verified=result["derivative_verified"], root=result["root_checks"],
                         spectrum=result["resolved_checks"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "prepare", "review"))
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--repeat", action="append", type=int, default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    require(not args.output or args.mode == "review", "Final review required")
    data = advance(args.mode, args.count, args.repeat)
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(data, indent=2, sort_keys=True, allow_nan=False), file=stream)
    print({k: data[k] for k in ("prepared", "tag", "status", "requested", "tree", "stops") if k in data})
