"""Check pointwise P7 implicit AD inside the guarded log density.

Each control has its own synthetic datum. The resolved transfer has already
been differentiated in both directions at that state. The streamed CKD
calculation below solves and linearizes the physical column afresh.
"""

from time import perf_counter

import jax
import numpy as np

import check_rce_p7_stream_device_2026_12_15 as stream
from check_rce_p7_device_2026_12_15 import (
    ROOT, Path, argparse, gas, implicit, json, pin, read, require, serializable, verify,
)
from check_rce_p7_stream_device_2026_12_15 import device
import guarded_controls

PULL = ROOT/"results/rce_p7_spectral_pullback_2026_12_15.json"
PREVIOUS = [stream.MONOLITH, ROOT/"results/rce_p7_band_device_2026_12_15.json"]
LIMIT = 8500000000


def measurements(refs, data):
    require(data["status"] == "complete" and data["seed"] == 20261014 and data["resolving_power"] == 700.
            and data["coefficient_compatibility"]["reads"] == 1344, "Incomplete resolved transfer")
    sigma = np.array(data["sigma"])
    noise = np.random.default_rng(data["seed"]).normal(size=121)
    records = []
    for ref, r in zip(refs, data["results"], strict=True):
        require(r["name"] == ref["name"] and np.array_equal(r["parameters"], ref["p"])
                and np.array_equal(r["temperature"], ref["t"]) and r["chunks"] == 84 and r["splits"] == 0
                and np.array_equal(r["temperature_response"], ref["record"]["temperature_response"])
                and np.array_equal(noise/sigma, r["score"]), "Unpaired score")
        residual = (r["observed"]-np.asarray(r["prediction"]))/sigma
        np.testing.assert_allclose(noise, residual, atol=1.e-12, rtol=0.)
        direct = np.asarray(r["jacobian"]).T @ (noise/sigma)
        g = np.asarray(r["partials"])
        adjoint = np.asarray(r["temperature_response"]).T @ g[:-3] + g[-3:]
        for x in (r["direct"], r["adjoint"], adjoint):
            np.testing.assert_allclose(x, direct, atol=1.e-8, rtol=1.e-9)
        records.append(dict(p=ref["p"], t=ref["t"], value=-.5*(residual@residual),
                            partials=g, gradient=direct))
    return records


def check(ref, record, response, weights, allowed):
    state, (diag, value, direct, reverse) = response
    row = device.check(ref, state, weights, allowed)
    row.update(diagnostics=diag._asdict(), density_jvp=direct, density_vjp=reverse)
    require(diag.primal_status == 0 and diag.derivative_status == state[0].derivative_status,
            "Different certificates")
    if not allowed:
        require(diag.status == implicit.LogProbStatus.DERIVATIVE_INVALID and np.isneginf(value)
                and not np.any(direct) and not np.any(reverse), "Invalid score leaked")
        return dict(row, log_prob="-inf")
    require(diag.status == implicit.LogProbStatus.ACCEPTED, "Measured score rejected")
    np.testing.assert_allclose(value, record["value"], rtol=0., atol=1.e-7)
    np.testing.assert_allclose(direct, reverse, rtol=1.e-10, atol=1.e-8)
    relative = float(np.linalg.norm(direct-record["gradient"])/np.linalg.norm(record["gradient"]))
    require(relative <= 1.e-4, "Total density response changed")
    return dict(row, log_prob=value, gradient_reference=record["gradient"], relative_score_error=relative)


def run(output):
    start = perf_counter()
    refs, sources = device.controls()
    data = read(PULL)
    controls = measurements(refs, data)
    files = [__file__, stream.__file__, stream.broadband.__file__, guarded_controls.__file__,
             ROOT/"tests/rce_study/test_guarded_controls.py", PULL, *PREVIOUS]
    for f in PREVIOUS:
        failed = read(f)
        require(failed["status"] == "incomplete" and sum(failed["memory"].values()) > LIMIT
                and not failed["checks"] and failed["error"] == "ValueError: Large compiled working set",
                "Unrecognized predecessor")
        sources.extend(failed["inputs"])
    sources.extend([*data["inputs"], *map(pin, files)])
    for item in sources:
        verify(item)
    report = dict(schema="exojax.p7-guarded/1", status="running", inputs=sources, checks=[],
                  scope="Two certified initial equilibria. Local Gaussian scores only.",
                  likelihood="Independent errors, additive constants omitted", limit_bytes=LIMIT,
                  hmc_ready=False)

    def save(stage):
        report.update(stage=stage, seconds=perf_counter()-start)
        output.write_text(json.dumps(serializable(report), allow_nan=False))
        print(round(report["seconds"], 2), stage, flush=True)

    try:
        with gas.opened(report, save) as (column, context, _):
            require(all(report[k] == data[k] for k in
                        ("sigma", "prior_lower", "prior_upper", "manifest", "observation_sha256"))
                    and column.pressure.size == 32 and len(column.ckd) == 8, "Different model")
            # The bound object populates the opacity objects in column.ckd.
            fn = guarded_controls.control_actions(stream.streamed_column(column), controls,
                                                 np.array(data["prior_lower"]), np.array(data["prior_upper"]))
            action = context.bind(fn, column)

            def inputs(row, allowed):
                p = row["p"].copy()
                if not allowed:
                    p[1] = np.nextafter(p[1], np.inf)
                return p, row["t"], row["mask"], np.sin(np.arange(1., 34.))

            save("lower")
            lowered = action.lower(*inputs(refs[0], True))
            save("compile")
            executable = lowered.compile()
            stats = executable.memory_analysis()
            fields = ["argument_size_in_bytes", "temp_size_in_bytes", "output_size_in_bytes"]
            report["memory"] = {k: int(getattr(stats, k)) for k in fields}
            save("memory_checked")
            require(sum(report["memory"].values()) <= LIMIT, "Large compiled working set")
            for i, permit in [(0, False), (0, True), (1, True)]:
                args = inputs(refs[i], permit)
                response = jax.block_until_ready(executable(*args))
                report["checks"].append(check(refs[i], controls[i], response, args[-1], permit))
                save(refs[i]["name"] if permit else "rejection")
        require(context.restored, "Unrestored adapter")
        for item in sources:
            verify(item)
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
