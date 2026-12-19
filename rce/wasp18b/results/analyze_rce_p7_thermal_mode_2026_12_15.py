"""Audit the initial heating in entropy coordinates with the actual thermal bindings."""

import argparse
import json
from pathlib import Path

import numpy as np

import check_rce_p7_thermal_mode_2026_12_15 as trial
from check_rce_p7_thermal_mode_2026_12_15 import ROOT, STEPS, bank, energy, pin, read, require, verify


SOURCE = ROOT/"results/rce_p7_thermal_mode_2026_12_15.json"
DIGEST = "e1707f50acd7fa04c7b0a7d449f2cd30a440caf34bf74bfb14584096d6fdc13e"


def review():
    data = read(verify(dict(path=SOURCE, sha256=DIGEST)))
    info, files, x, mode, capacity, reference, slope = trial.inputs()
    report = data["report"]
    rows = list(map(json.loads, (ROOT/"results/rce_p7_bank_2026_12_15_1.jsonl").read_text().splitlines()))
    previous = rows[-1]["report"]
    # The direct heat flux does not open the resolved line coefficient reader.
    require("coefficient_compatibility" not in report and report["inputs"] == files
            and report["runtime"]["backend"] == "cpu" and report["runtime"]["x64"]
            and report["gas_binding_restored"] and all(report[k]["restored"] for k in
                ("execution_adapter", "diffgrid_compatibility", "merged_continuation_execution")),
            "Unexpected thermal bindings")
    for header in (report, previous):
        require(dict(header["runtime"]["execution_adapter"], restored=True) == header["execution_adapter"],
                "Inconsistent adapter")
    for key in set(report)-{"inputs", "execution_adapter", "runtime"}:
        require(report[key] == previous[key], "Different atmosphere")
    for key, value in report["runtime"].items():
        if key != "execution_adapter":
            require(value == previous["runtime"][key], "Different runtime")
    old = previous["execution_adapter"]
    for key, value in report["execution_adapter"].items():
        if key == "bindings":
            require(len(value) == 3 and all(v in old[key] for v in value), "Unknown thermal binding")
        else:
            require(value == old[key], "Changed adapter")
    setup = read(bank.job.setup.SAVED)
    state, = [r for r in rows if r["event"] == "root" and r["index"] == info["index"]]
    column = setup["configuration"]["column"]
    reduced = energy.stability.reduce_energy(np.asarray(state["jacobian"])[:, :33], x,
        setup["domains"]["chemistry_pressure_bar"], column["pressure_boundaries_bar"],
        column["settings"]["gravity_cgs"], 1.e4, np.asarray(state["native"]["convective_mask"]))
    ds = mode[:-1]*reduced.heat_capacity_J_kg_K[:-1]
    rate = info["rate_per_s"]
    np.testing.assert_allclose(reduced.log_temperature_basis@ds, mode, atol=1.e-14, rtol=1.e-10)
    np.testing.assert_allclose(reduced.operator@ds, rate*ds, atol=1.e-13, rtol=1.e-9)
    np.testing.assert_allclose(reduced.cell_capacity, capacity, rtol=1.e-12)
    q = np.asarray(data["residuals"])
    require(data["mode"] == bank.job.serializable(info) and tuple(data["amplitudes_K"]) == STEPS
            and q.shape == (len(STEPS), 65) and np.isfinite(q).all() and np.max(q[:, 33:]) < 0.,
            "Different perturbations")
    diff = abs(q[0]-reference)
    require(max(diff[:33]) <= .001 and max(diff[33:]) <= 1.e-8, "Unpaired central flux")
    k = info["peak_layer"]
    heat = np.diff(q[:, :33]-q[0, :33], axis=1)
    expected = rate*ds*reduced.group_capacity
    np.testing.assert_allclose(expected, np.diff(slope[:33]), rtol=1.e-7, atol=1.e-5)
    temperatures = np.exp(x[:-1])
    checks = []
    for i in range(2, len(STEPS), 2):
        h = STEPS[i]
        signed = np.array([heat[i], -heat[i-1]])/h
        measured = signed.mean(axis=0)
        modes = measured/reduced.cell_capacity*temperatures/rate
        entropy = (q[i, 33:]-q[i-1, 33:])/(2*h)
        checks.append(dict(step_K=h, forward_per_s=signed[0, k]*rate/expected[k],
            backward_per_s=signed[1, k]*rate/expected[k], peak_per_s=rate*modes[k],
            maximum_mode_error=max(abs(modes-mode[:-1]*temperatures)),
            relative_heating_error=np.linalg.norm(measured-expected)/np.linalg.norm(expected),
            relative_entropy_error=np.linalg.norm(entropy-slope[33:])/np.linalg.norm(slope[33:]),
            bottom_change_cgs=max(abs(q[i-1:i+1, 32]-q[0, 32]))))
    confirmed = all(max(r["relative_heating_error"], r["maximum_mode_error"], r["relative_entropy_error"]) < .005
                    and min(r["forward_per_s"], r["backward_per_s"]) > 0. and r["bottom_change_cgs"] < .1
                    for r in checks[:2])
    items = [*files, pin(SOURCE), pin(__file__), report["manifest"]]
    archive = {str(verify(item).relative_to(ROOT)): item["sha256"] for item in items}
    return bank.job.serializable(dict(schema="exojax.p7-mode/2", archive=archive, mode=info, checks=checks,
            nominal_flux_error=max(diff[:33]), maximum_entropy_excess=np.max(q[:, 33:]),
            growth_confirmed=confirmed, global_stability_established=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = review()
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2), file=stream)
    print(result["growth_confirmed"], result["checks"][:2])
