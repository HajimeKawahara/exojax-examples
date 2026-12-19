"""Pair a stopped spectrum with the exact cubic and both transfer derivatives."""

import argparse
import json
from pathlib import Path

import numpy as np

import analyze_rce_p8_energy_2026_12_15 as receipts
import measure_rce_p8_clip_2026_12_15 as response
import measure_rce_p8_transition_2026_12_15 as physical
from measure_rce_p8_clip_2026_12_15 import ROOT, pin, read, require, verify

STUDY = ROOT/"mceg/studies/wasp18b"
B = "results/rce_p8_transition_2026_12_15_1_audit_b"
TOL = 64*np.finfo(float).eps


def capture(archive, entries):
    for entry in entries:
        name = str(verify(entry).relative_to(ROOT))
        require(archive.setdefault(name, entry["sha256"]) == entry["sha256"], "Conflicting source")


def stopped():
    archive = {}
    root, checked = receipts.paired(B, "b_root", archive)
    spectrum, observed = receipts.paired(B, "b", archive)
    data = read(spectrum)
    actual = physical.audit_spectrum(spectrum)
    require(all(observed[k] == v for k, v in actual.items()) and actual["evidence_audit_passed"]
            and checked["root_verified"] and actual["branch"] == "b" and pin(root) == data["root"]
            and not actual["physical_response_verified"] and data["replay_sigma"] == 0.
            and all(d["passed"] for r in actual["comparisons"] for d in r["checks"])
            and data["diagnostics"]["splitting_clip_counts"] == [[1, 1, 1]], "Different stop")
    files = [__file__, receipts.__file__, physical.__file__, physical.spectral.spectra.__file__,
             ROOT/(B+"_plan.json"), ROOT/(B+"_status.json")]
    capture(archive, [*map(pin, files), *actual["inputs"], data["request"], data["measurements"]])
    return dict(schema="exojax.p8-clip-stop/1", archive=archive, branch="b", position=1,
            parameters=read(root)["fixed_parameters"], model_sha256=data["model_fingerprint"]["sha256"],
            source=pin(spectrum), diagnostics=data["diagnostics"], comparisons=actual["comparisons"],
            restored=data["contexts_restored"], physical_response_verified=False, numerical_exclusion=False)


def review(path):
    first = STUDY/"clip_stop.json"
    prior = read(first)
    state = read(path)
    require(state["stage"] == "complete" and state["source"] == prior["source"]
            and all(state[k]["restored"] for k in ("coefficient_compatibility", "execution_adapter",
                "diffgrid_compatibility", "cell_source_reconstruction", "merged_continuation_execution"))
            and state["coefficient_compatibility"]["reads"] == state["selected_archives"],
            "Incomplete transfer")
    scan, saved = response.validate(verify(state["location"]))
    require(saved["diagnostics"] == prior["diagnostics"] and scan["source"] == prior["source"]
            and saved["model_fingerprint"]["sha256"] == prior["model_sha256"]
            and state["manifest"] == scan["manifest"] and not prior["physical_response_verified"],
            "Wrong physical profile")
    events = scan["events"]
    with np.load(verify(state["measurements"])) as z, np.load(verify(saved["measurements"])) as full:
        for key, values in [("temperature", full["temperature_K"][0]), ("sigma", full["sigma"]),
                            ("jacobian", full["spectral_jacobian"])]:
            require(np.array_equal(z[key], values), "Changed state")
        for event in events:
            row = event["row"]
            require(event["log_temperature"] == np.log(z["temperature"][row])
                    and np.array_equal(event["direction"], full["temperature_response"][row]/z["temperature"][row]),
                    "Changed response direction")
        checked = response.assess(z, events)
        require(checked == state["comparison"], "Changed transfer effect")
    locations = []
    count = np.zeros(3, dtype=int)
    for event, side in zip(events, checked["intervals"], strict=True):
        t = abs(event["floor"]+side["floor_distance"])*TOL
        active = ((abs(side["floor_distance"]) <= t) & (abs(side["slope"]*np.array(event["direction"])) > t))
        count += active
        locations.append(dict(species=event["species"], row=event["row"], chunk=event["chunk"],
            wavenumber_cm1=event["nu"], wavelength_um=1.e4/event["nu"], column=event["column"],
            distance_in_spacing=side["floor_distance"]/abs(np.spacing(event["floor"])),
            near_exact=active.tolist(), **side))
    closure = bool(checked["bitwise_unchanged"] and checked["all_sides_resolved"]
            and checked["controls"] > 0 and checked["maximum_jump_in_spacing"] < .5
            and np.array_equal(count, scan["split"]))
    archive = prior["archive"].copy()
    capture(archive, [pin(__file__), pin(first), pin(path), state["location"], state["measurements"],
                      *state["inputs"]])
    return dict(schema="exojax.p8-clip-transfer-audit/1", archive=archive, model_sha256=prior["model_sha256"],
        source=state["source"], original_verified=False, diagnostics=prior["diagnostics"],
        expanded_window=8, temperature_radius_K=2.e-8, locations=locations, exact_counts=count.tolist(),
        changed_detector_derivatives=not checked["bitwise_unchanged"],
        comparison={k:v for k,v in checked.items() if k != "intervals"}, local_clip_check=closure,
        scope="Numerical sensitivity of the specified R=700 observation to both slope choices at the saved state.",
        limitations="The rational bounds enclose the input cubic. Transfer sensitivities use the measured atmosphere. No continuum or global prior bound.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = review(args.report) if args.report else stopped()
    with args.target.open("x") as out:
        print(json.dumps(result, indent=2, allow_nan=False), file=out)
    print(result.get("comparison"), result.get("local_clip_check"), len(result["archive"]))
