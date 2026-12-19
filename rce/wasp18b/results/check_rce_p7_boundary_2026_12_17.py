"""Check the first physical P7 proposal that rounded to the C/O lower bound.

Use inward differences in physical C/O. Separately compare the total
gradient in the original finite logits used by the sampler.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np

import check_rce_p7_curvature_2026_12_16 as parent
import replay_rce_p7_logits_2026_12_16 as logits
from check_rce_p7_curvature_2026_12_16 import ROOT, STUDY, audit, current, digest, initial, name, pin
from check_rce_p7_curvature_2026_12_16 import require, responses, reviewed, score, trial


SCOPE = "First rounded proposal of the second fixed stream. Repeat the center and eleven physical neighbors."
H = 1.25e-5


def setup():
    report, replay = STUDY/"fixed_8.json", STUDY/"requests_fixed_8.json"
    proof, saved = reviewed(report), reviewed(replay)
    source, = [ROOT/k for k in saved["archive"] if k.endswith(".jsonl")]
    require(saved["archive"][name(report)] == digest(report) and proof["numerical_replay_passed"]
            and saved["replay"]["exact_events"] and saved["kernel_sha256"] == digest(logits.hmc_util.__file__)
            and saved["archive"][name(source)] == proof["archive"][name(source)] == digest(source),
            "Unverified eight-draw trial")
    rows = audit.continuation.read_rows(source)
    settings = rows[0]["settings"]
    meta, base, files = current.experiment()
    same = {k: base[k] for k in ("lower", "upper", "sigma", "observed")}
    bank = responses(rows)
    run, z = logits.record(settings, 1, bank)
    require(run["status"] == "complete" and run == rows[-1]["runs"][1] == saved["runs"][1]
            and all(settings[k] == v for k, v in same.items()), "Changed path")
    i = next(i for i, p in enumerate(run["visited"]) if p[1] == settings["lower"][1])
    p = run["visited"][i]
    center, = [r for r in rows if r["event"] == "root" and r["parameters"] == p]
    files.extend(map(pin, (report, replay, source, __file__, parent.__file__, logits.__file__,
                           score.__file__, audit.recovery.__file__)))
    design = dict(same, point=p, name="fixed_8", index=i, logits=z[i].tolist(), error=float(z[i, 1]))
    return (meta, design, files), (center, *bank[tuple(p)])


def stencil(plan):
    point = np.array(plan["point"])
    require(point[1] == plan["lower"][1] == .2, "Different boundary")
    for i, axis in enumerate(np.eye(3)):
        for k in ((0, 1, 2, 4) if i == 1 else (-2, -1, 1, 2)):
            x = point+k*H*axis
            require(np.all((plan["lower"] <= x) & (x <= plan["upper"])), "Invalid probe")
            yield i, H, x


def scores(plan, center, raw, bank):
    lo, hi, y, s, p, z = map(np.array, (plan[k] for k in ("lower", "upper", "observed", "sigma", "point", "logits")))
    row, f, j = center
    repeated = raw[tuple(p)]
    require(np.array_equal(trial.nuts.box(z, lo, hi)[0], p) and np.all(np.isfinite(z))
            and all(repeated[k] == row[k] for k in ("temperature", "temperature_response"))
            and all(np.array_equal(a, b) for a, b in zip(bank[tuple(p)], (f, j), strict=True)), "Changed center")
    density = score.tangent.linear_control.density(p, f, j, y, s)
    (_, status), grad = jax.value_and_grad(trial.nuts.transformed(density, lo, hi), has_aux=True)(z)
    u = np.asarray(jax.nn.sigmoid(z))
    scale = (hi-lo)*u*(1.-u)
    physical = j.T@((y-f)/s**2)
    expected = physical*scale+1.-2.*u
    require(int(status.status) == 0 and jax.config.x64_enabled and scale[1] > 0., "Invalid score")
    np.testing.assert_allclose(-grad, expected, rtol=1.e-10, atol=1.e-8)
    checks = []
    for i, axis in enumerate(np.eye(3)):
        for h in (H*2, H):
            points = [tuple(p+k*h*axis) for k in ((1, 2) if i == 1 else (-1, 1))]
            changes = []
            for key in points:
                delta = (bank[key][0]-f)/s
                changes.append(np.r_[np.subtract(raw[key]["temperature"], row["temperature"]), delta,
                                     ((y-f)/s-.5*delta)@delta])
            left, right = changes
            fd = (4.*left-right if i == 1 else right-left)/(2.*h)
            mask = all(raw[q]["native"]["convective_mask"] == row["native"]["convective_mask"]
                       for q in [tuple(p), *points])
            dt = np.array(row["temperature_response"])[:, i]
            a = float(np.max(abs(fd[:len(dt)]-dt)/(.005+.005*abs(dt))))
            df = j[:, i]/s
            b = float(np.linalg.norm(fd[len(dt):-1]-df)/max(1., np.linalg.norm(df)))
            c = float(abs(fd[-1]-physical[i])/max(1., abs(physical[i])))
            logit_score = fd[-1]*scale[i]+1.-2.*u[i]
            if i == 1:
                # Both neighbors also round to 0.2, so only the log prior changes.
                dz = h/H*.0005
                [(xm, lm), (xp, lp)] = [trial.nuts.box(z+sign*dz*axis, lo, hi) for sign in (-1, 1)]
                require(np.array_equal(xm, p) and np.array_equal(xp, p), "Different rounded likelihood")
                logit_score = float(lp-lm)/(2.*dz)
            d = float(abs(logit_score-expected[i])/max(1., abs(expected[i])))
            checks.append(dict(axis=i, step=h, mask_equal=mask, temperature_scaled=a, spectrum_relative=b,
                               physical_relative=c, logit_relative=d, likelihood_term=float(physical[i]*scale[i]),
                               transformed_score=float(expected[i]), finite_score=float(logit_score),
                               passed=bool(mask and a <= 1. and max(b, c, d) <= 1.e-4)))
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "review"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    design, center = setup()
    with patch.multiple(score, SCOPE=SCOPE, scores=scores, stencil=stencil):
        if args.mode == "plan":
            print(design[1]["index"], design[1]["point"], design[1]["logits"], len(list(stencil(design[1]))))
        elif args.mode == "run":
            with current.active(), patch.multiple(initial, SCOPE=SCOPE, experiment=lambda: design), \
                    patch.object(trial, "batch", score.batch):
                initial.run(args.path)
        else:
            result = score.review(args.path, design, center, False)
            result["schema"] = "exojax.p7-boundary/1"
            result["carbon_logit"] = result.pop("weighted_norm")
            result.update(index=design[1]["index"], logits=design[1]["logits"])
            if args.output:
                with args.output.open("x") as out:
                    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=out)
            print(result["passed"], result["checks"])
