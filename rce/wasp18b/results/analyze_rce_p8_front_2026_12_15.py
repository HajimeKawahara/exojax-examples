"""Recheck a C482 local continuation or a displaced front and its source chain."""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_rce_p8_displacement_2026_12_15 as shape
import analyze_rce_p8_energy_2026_12_15 as receipts
import check_rce_p8_front_2026_12_15 as shifted
import measure_rce_p8_turn_2026_12_15 as turn
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


PROTOCOLS = {"turn": ("turn_2026_12_15", turn), "front": ("front_2026_12_15_audit", shifted)}


def review(kind):
    tag, driver = PROTOCOLS[kind]
    prefix = "results/rce_p8_" + tag
    status = ROOT / (prefix + "_status.json")
    state = read(status)
    plan = read(verify(state["plan"]))
    require(state["status"] == "complete" and state["completed_stages"] == ["a", "a_audit"]
            and not state["hmc_ready"] and plan["drivers"]["review"] == pin(driver.__file__)
            and plan["branches"] == ["a"] and read(verify(plan["control"]))["controls_passed"],
            "Unfinished or unpaired trial")
    archive = {}
    path, receipt = receipts.paired(prefix, "a", archive)
    saved, actual = read(path), driver.audit(path)
    require(actual["evidence_audit_passed"] and all(receipt[k] == v for k, v in actual.items()),
            "Independent replay changed")
    a = turn.checked.anchor("b")
    b = turn.checked.anchor("a")
    for item in [*map(pin, (__file__, receipts.__file__, shape.__file__, status)), state["plan"],
                 *plan["inputs"], *actual["inputs"], *a.inputs, *b.inputs,
                 saved["physical_batch_controls"]["measurements"], saved["independent_measurements"]]:
        key = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(key, item["sha256"]) == item["sha256"], "Changed source")
    rows = saved["points"]
    errors = actual["comparison"]["independent_flux_errors_cgs"]
    states = []
    for point, balance in zip(rows, errors, strict=True):
        s = point["native_state"]
        t, p = np.asarray(point["temperature_K"]), np.asarray(point["parameters"])
        f = np.asarray(s["radiative_flux"])+s["convective_flux"]-saved["internal_flux_cgs"]
        require(s["status"] == s["iterations"] == 0 and s["converged"] and s["physics_valid"]
                and s["domain_valid"] and np.max(abs(f)) <= .1
                and np.array_equal(p[:-1], a.p[:-1]) and (kind == "turn" or np.array_equal(p, a.p)),
                "Invalid physical root")
        edge, i, _ = shape.geometry(a.saved, t)
        states.append(dict(parameters=p.tolist(), steps=len(point["path"]), log_shift=float(p[-1]-a.p[-1]),
            temperature_at_169_K=float(t[169]), drop_interface=i, pressure_bar=float(np.exp(edge[i])),
            native_balance_cgs=float(np.max(abs(f))), block_balance_cgs=balance,
            active=(1+np.flatnonzero(point["mask"])).tolist()))
    result = dict(schema="exojax.p8-front-study/1", comparison=actual["comparison"], archive=archive,
        parameters=a.p.tolist(), trials=states, native_roots=len(states), all_verified=actual["root_verified"],
        blocks=len(saved["independent_spectral_blocks"]), elapsed_s=saved["elapsed_seconds"],
        anchor=saved["seed"]["sha256"], model_sha256=saved["model_fingerprint"]["sha256"],
        original_A_verified=False, global_endpoint_verified=False, hmc_ready=False)
    if kind == "front":
        current = a.saved, np.array(rows[0]["temperature_K"])
        result.update(scope="Different front index at the original C482 parameters. Identity is unresolved.",
            from_A450=shape.compare((b.saved, b.t), current), to_B482=shape.compare(current, (a.saved, a.t)))
    else:
        result.update(scope="Prescribed temperature with a free irradiation amplitude. Every energy equation retained.")
        pair = actual["comparison"]["pairs"]
        if pair:
            r, s = [rows[i] for i in pair]
            delta = np.asarray(r["temperature_K"])-s["temperature_K"]
            require(r["parameters"] == s["parameters"] and abs(delta[turn.NODE]) > 0., "Invalid matching pair")
            result["pair_separation_K"] = float(np.max(abs(delta)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=PROTOCOLS)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    record = review(args.kind)
    if args.output:
        with args.output.open("x") as stream:
            print(json.dumps(record, indent=2, sort_keys=True, allow_nan=False), file=stream)
    print(record["all_verified"], record["comparison"])
