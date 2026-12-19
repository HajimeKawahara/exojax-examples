"""Exercise the native implicit device solver on two physical P7 controls.

Use the unchanged nonlinear column at the two archived equilibria. The
smoothness test is restricted to these audited points. No interpolation
between positions, trajectory proposal or observational fit is performed.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

import _rce_p7_centered_2026_12_15 as gas
import implicit_controls
from exojax.atm import rce_device_implicit as implicit
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify
from rce_wasp18b_validation import serializable

FD = ROOT/"results/rce_wasp18b_p8_temperature_derivatives.json"
SIDES = ROOT/"results/rce_wasp18b_p8_rorr_sided_derivatives.json"


def controls():
    fd, sides = read(FD), read(SIDES)
    require(fd["status"] == sides["status"] == "complete" and fd["temperature_checks_passed"]
            and pin(FD) in sides["inputs"], "Unpaired derivative measurements")
    sources = [*map(pin, [FD, SIDES, __file__, gas.setup.__file__, implicit.__file__, implicit_controls.__file__,
                          ROOT/"src/exojax/atm/rce_device.py", ROOT/"examples/_rce_wasp18b.py",
                          ROOT/"results/rce_wasp18b_explicit_ckd.py"]),
               *fd["inputs"], *sides["inputs"], *gas.inputs()]
    for source in sources:
        verify(source)
    references = []
    for name, r, s in zip(("prior_00", "prior_13"), fd["runs"], sides["runs"], strict=True):
        slopes = s["directions"]
        worst = max(x["side_difference_over_fixed_temperature_forcing"] for x in slopes)
        margin = min(r["temperature_margins"]["table_knots_K"].values())
        require(r["case"] == s["case"] and name == r["case"]["name"]
                and r["audit"]["strict_root_and_independent_flux"] and r["strict_complementarity"]
                and r["temperature_derivative_check_passed"] and len(r["probes"]) == 12
                and len(slopes) == 5 and np.array_equal([x["direction"] for x in slopes[:3]], np.eye(3))
                and max(x["mixed_primal_error"] for x in slopes) < 1.e-10 and worst < 1.e-12
                and margin > 1.e-9 and r["temperature_margins"]["domain_K"] > 1.e-9,
                "Unsupported local response")
        state = r["state"]
        t = np.r_[state["temperature"], state["bottom_temperature"]]
        references.append(dict(name=name, p=np.array(r["case"]["parameters"]), t=t,
            mask=np.array(state["convective_mask"]), margin=margin, worst=worst, record=r))
    return references, sources


def check(reference, measurements, weights, allowed):
    result, dt, reverse = measurements
    dt, reverse = np.asarray(dt), np.asarray(reverse)
    state, r = result.state, reference["record"]
    t = np.r_[state.temperature, state.bottom_temperature]
    require(state.converged and state.status == state.iterations == 0
            and state.physics_valid and state.domain_valid and np.array_equal(state.convective_mask, reference["mask"])
            and np.max(abs(t-reference["t"])) < 1.e-9
            and np.max(abs(np.asarray(state.radiative_flux)-r["state"]["radiative_flux"])) < .001,
            "Different nonlinear equilibrium")
    if not allowed:
        require(not result.derivative_valid and result.derivative_status == implicit.DerivativeStatus.NONSMOOTH_PHYSICS
                and np.all(dt == 0.) and np.all(reverse == 0.), "Unverified derivative returned")
        return dict(rejected=True, status=int(result.derivative_status))
    require(result.derivative_valid and result.derivative_status == 0 and result.linear_residual <= 1.,
            "Invalid implicit solution")
    old = np.asarray(r["temperature_response"])
    errors = []
    for lo, hi in zip(r["probes"][::2], r["probes"][1::2], strict=True):
        require(lo["axis"] == hi["axis"] and lo["sign"] == -1 and hi["sign"] == 1
                and lo["step"] == hi["step"], "Wrong derivative pair")
        pair = []
        for item in (lo, hi):
            model = item["state"]
            require(model["converged"] and model["status"] == 0 and model["convective_mask"] == reference["mask"].tolist(),
                    "Failed nonlinear difference")
            pair.append(np.r_[model["temperature"], model["bottom_temperature"]])
        slope = (pair[1]-pair[0])/(2*hi["step"])
        target = dt[:, hi["axis"]]
        errors.append(float(np.max(abs(slope-target)/(.005+.005*abs(target)))))
    change = float(np.max(abs(old-dt)/(.005+.005*abs(old))))
    np.testing.assert_allclose(reverse, weights@dt, rtol=1.e-10, atol=1.e-8)
    require(max([change, *errors]) <= 1., "Failed derivative controls")
    return dict(name=reference["name"], parameters=reference["p"], state=state._asdict(),
                linear_residual=result.linear_residual, minimum_margin=jnp.min(result.complementarity_margin),
                temperature_response=dt, pullback=reverse, weights=weights, normalized_matrix_change=change,
                normalized_fd_errors=errors, max_rorr_side=reference["worst"], knot_margin_K=reference["margin"])

def run(output, *, maximum_bytes=8500000000, factory=implicit_controls.linearize_controls, extra=()):
    start = perf_counter()
    refs, sources = controls()
    report = dict(schema="exojax.device-p7/1", inputs=sources+list(map(pin, extra)), checks=[],
                  scope="Two audited physical points only. The solver accepts a certified initial state.",
                  status="running")

    def save(stage):
        report.update(stage=stage, seconds=perf_counter()-start)
        print(round(report["seconds"], 2), stage, flush=True)
        output.write_text(json.dumps(serializable(report), allow_nan=False))

    try:
        with gas.opened(report, save) as (column, context, _):
            verify_device = context.bind(factory(column, refs), column)
            require(column.pressure.size == 32 and len(column.ckd) == 8, "Different column")
            def inputs(row, allowed):
                p = row["p"].copy()
                if not allowed:
                    p[1] = np.nextafter(p[1], np.inf)
                return p, row["t"], row["mask"], np.sin(np.arange(1., 34.))

            save("lower")
            lowered = verify_device.lower(*inputs(refs[0], True))
            save("compile")
            executable = lowered.compile()
            stats = executable.memory_analysis()
            fields = ["argument_size_in_bytes", "temp_size_in_bytes", "output_size_in_bytes"]
            report["memory"] = {k: int(getattr(stats, k)) for k in fields}
            save("memory_checked")
            require(sum(report["memory"].values()) <= maximum_bytes, "Large compiled working set")
            for ref, allowed in [(refs[0], False), (refs[0], True), (refs[1], True)]:
                args = inputs(ref, allowed)
                got = jax.block_until_ready(executable(*args))
                report["checks"].append(check(ref, got, args[-1], allowed))
                save(ref["name"] if allowed else "rejection")
        require(context.restored, "Active preparation adapter")
        report.update(status="complete", restored=True)
        save("complete")
    except BaseException as exc:
        report.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        save("stopped")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.touch(exist_ok=False)
    run(args.output)
