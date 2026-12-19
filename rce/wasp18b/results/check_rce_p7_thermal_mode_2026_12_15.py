"""Check the growing radiative mode of P7 prior anchor 4.

The direct test perturbs the temperature in both directions. There is
no new equilibrium solve between the perturbation and the heat flux.
"""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np

import analyze_rce_p7_bank_2026_12_15 as prior
from analyze_rce_p7_bank_2026_12_15 import ROOT, bank, energy, pin, read, require, verify


STUDY = ROOT/"mceg/studies/wasp18b"
STEPS = (0., -.001, .001, -.01, .01, -.1, .1, -1., 1., -5., 5.)


def inputs():
    """Build the temperature equation independently of the entropy reduction."""
    base, _, files = bank.inputs()
    proof = STUDY/"bank.json"
    source = ROOT/"results/rce_p7_bank_2026_12_15_1.jsonl"
    checked = read(proof)
    require(checked["full_design"] and checked["differences_passed"] and
            pin(source)["sha256"] == checked["archive"][str(source.relative_to(ROOT))], "Changed prior")
    candidate, = [s for s in checked["states"] if s["energy"]["unstable"]]
    rows = list(map(json.loads, source.read_text().splitlines()))
    state, = [r for r in rows if r["event"] == "root" and r["index"] == 4]
    t, p = np.array(state["temperature"]), np.array(state["parameters"])
    require(candidate["index"] == 4 and state["step"] == 0. and p.tolist() == candidate["parameters"]
            and not any(state["native"]["convective_mask"]) and state["native"]["converged"]
            and energy.rates(state, base) == candidate["energy"], "Changed reference")
    pressure = np.asarray(base["domains"]["chemistry_pressure_bar"])
    setup = base["configuration"]["column"]
    mass = np.diff(setup["pressure_boundaries_bar"])*1.e6/setup["settings"]["gravity_cgs"]
    j = np.asarray(state["jacobian"])[:, :33]
    cp = -np.diag(j[33:, :32])*np.diff(np.log(pressure))*1.e4
    capacity = mass*cp*1.e4*t[:-1]
    require(np.all(capacity > 0.) and j[32, 32] > 0., "Invalid thermal scale")
    # Eliminate the massless bottom with a zero change in the last flux.
    lift = np.vstack((np.eye(32), -j[32, :-1]/j[32, 32]))
    matrix = np.diff(j[:33]@lift, axis=0)/capacity[:, None]
    rates, modes = np.linalg.eig(matrix)
    i = np.argmax(rates.real)
    rate = rates[i].real
    require(rates[i].imag == 0. and np.sum(rates.real >= 0.) == 1 and
            abs(rate-candidate["energy"]["slowest_per_s"]) < 1.e-13, "Changed growth rate")
    direction = lift@modes[:, i].real
    k = int(np.argmax(abs(t*direction)))
    direction /= t[k]*direction[k]
    heating = np.diff(j[:33]@direction)
    expected = heating*t[:-1]/capacity
    np.testing.assert_allclose(expected, (rate*t*direction)[:-1], rtol=1.e-8, atol=1.e-13)
    require(k < 32 and abs(j[32]@direction) < 1.e-6, "Invalid mode at the bottom")
    info = dict(index=4, peak_layer=k, pressure_bar=pressure[k], temperature_K=t[k],
                pressure_nodes_bar=pressure, parameters=p, temperature_direction=t*direction,
                e_folding_hours=1./(3600.*rate), rate_per_s=rate,
                next_rate_per_s=np.sort(rates.real)[-2], peak_diagonal_per_s=matrix[k, k])
    files.extend(map(pin, (proof, source, __file__, prior.__file__, *energy.FILES)))
    for item in files:
        verify(item)
    return info, files, np.log(t), direction, capacity, np.asarray(state["q"]), j@direction


def evaluate(output):
    info, files, x, direction, _, _, _ = inputs()
    report = dict(inputs=files)
    start = monotonic()
    values = []

    def progress(label):
        print(round(monotonic()-start, 2), label, flush=True)

    with bank.check.centered.opened(report, progress) as (column, context, _):
        require(column.pressure.size == 32 and len(column.ckd) == 8, "Changed P7 column")
        forward = bank.job.blocks.prepare(column, context, width=32, workers=6)
        for h in STEPS:
            q, derivative = forward(x+h*direction, info["parameters"], derivative=False)
            require(derivative is None and np.max(q[33:]) < 0., "Changed stability constraints")
            values.append(q)
            progress(h)
    for item in files:
        verify(item)
    result = dict(report=report, mode=info, amplitudes_K=STEPS, residuals=values)
    with output.open("x") as stream:
        print(json.dumps(bank.job.serializable(result), allow_nan=False), file=stream)


def review(path):
    info, files, x, direction, capacity, reference, slope = inputs()
    receipt = pin(path)
    data = read(verify(receipt))
    report = data["report"]
    require(data["mode"] == bank.job.serializable(info) and report["inputs"] == files
            and report["runtime"]["backend"] == "cpu" and report["runtime"]["x64"]
            and report["gas_binding_restored"] and all(report[k]["restored"] for k in
                ("execution_adapter", "diffgrid_compatibility", "merged_continuation_execution",
                 "coefficient_compatibility")), "Changed experiment")
    values = np.asarray(data["residuals"])
    require(tuple(data["amplitudes_K"]) == STEPS and values.shape == (len(STEPS), 65)
            and np.isfinite(values).all() and np.max(values[:, 33:]) < 0., "Invalid perturbation")
    base = values[0]
    diff = np.abs(base-reference)
    require(max(diff[:33]) <= .001 and max(diff[33:]) <= 1.e-8, "Unpaired central flux")
    t = np.exp(x)
    mode = (t*direction)[:-1]
    rate = info["rate_per_s"]
    k = info["peak_layer"]
    checks = []
    for h, minus, plus in zip(STEPS[2::2], values[1::2], values[2::2], strict=True):
        flux = (plus[:33]-minus[:33])/(2*h)
        heating = np.diff(flux)
        heat_error = np.linalg.norm(heating-np.diff(slope[:33]))/np.linalg.norm(np.diff(slope[:33]))
        entropy = (plus[33:]-minus[33:])/(2*h)
        measured = heating*t[:-1]/capacity
        peak = np.diff(np.array([base, plus, minus])[:, :33], axis=1)[:, k]*t[k]/capacity[k]
        checks.append(dict(step_K=h, peak_per_s=measured[k], forward_per_s=(peak[1]-peak[0])/h,
                           backward_per_s=(peak[0]-peak[2])/h, relative_heating_error=heat_error,
                           maximum_mode_error=max(abs(measured/rate-mode)),
                           relative_entropy_error=np.linalg.norm(entropy-slope[33:])/np.linalg.norm(slope[33:]),
                           bottom_change_cgs=max(abs(minus[32]-base[32]), abs(plus[32]-base[32]))))
    confirmed = all(max(r["relative_heating_error"], r["maximum_mode_error"], r["relative_entropy_error"]) < .005
                    and min(r["forward_per_s"], r["backward_per_s"]) > 0. and r["bottom_change_cgs"] < .1
                    for r in checks[:2])
    archive = {str(verify(item).relative_to(ROOT)): item["sha256"] for item in [*files, receipt, report["manifest"]]}
    return bank.job.serializable(dict(schema="exojax.p7-mode/1", archive=archive, mode=info, checks=checks,
            nominal_flux_error=max(diff[:33]), maximum_entropy_excess=np.max(values[:, 33:]),
            growth_confirmed=confirmed, global_stability_established=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run", "review"))
    parser.add_argument("path", nargs="?", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "run":
        evaluate(args.path)
    elif args.mode == "plan":
        print(bank.job.serializable(inputs()[0]))
    else:
        result = review(args.path)
        if args.output:
            with args.output.open("x") as stream:
                print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2), file=stream)
        print(result["growth_confirmed"], result["checks"][:2])
