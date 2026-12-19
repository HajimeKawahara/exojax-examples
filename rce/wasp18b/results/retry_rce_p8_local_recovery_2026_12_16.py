"""Repeat a local recovery request stopped during table preparation.

Keep the original request generator and independently audit the fresh run.
Only the filenames of interrupted measurements change. No result from a
partial physical calculation can enter the fit.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

import check_rce_p8_local_recovery_2026_12_15 as fit
from check_rce_p8_local_recovery_2026_12_15 import ROOT, N, path, pin, read, require, verify

CHECKS = path.checks
BASE = "results/rce_p8_"


# These exact receipts already occur inside the next request's immutable history.
FROZEN = {
    "recovery_2026_12_15_122_0": "218d2ac8fc49ad2b55eed637ef0e8e3f664f14b4f36f9b40b9597ff90b7ea0ce",
    "recovery_2026_12_15_122_1_retry": "0f04c8ebb9fe310326253d566193d1f177c72cd07e1495eff3bfdebf21b78db6",
    "recovery_2026_12_15_122_2": "d8cb60e6bd44834b88897ecc0aec0efb2810dd43a404f19a15c1d7cd83216b52",
}
SCHEMA = "exojax.recovery-response/1"


def response(tag, data):
    """Derive the resolution from the physical records, independent of the P7 summary."""
    prefix = BASE+tag+"_p7"

    def source(suffix):
        key = prefix+suffix
        return verify(dict(path=ROOT/key, sha256=data["archive"][key]))

    request, root, spectrum, a, b = [read(source(s)) for s in
                                     ("_request.json", "_root.json", ".json", "_root_audit.json", "_audit.json")]
    layers = len(root["pressure_nodes_bar"])-1
    require(layers == N == request["layers"] == root["layers"] == spectrum["layers"] == a["layers"] == b["layers"]
            and a["evidence_audit_passed"] and b["evidence_audit_passed"] and data["derivative_verified"]
            and root["request"] == spectrum["request"] == pin(source("_request.json"))
            and data["model"] == request["model"] == root["model_fingerprint"]["sha256"] ==
            spectrum["model_fingerprint"]["sha256"] and len(root["points"]) == 5
            and all(len(t["mask"]) == layers for t in root["points"]), "Different physical grid")
    with np.load(source(".npz")) as z:
        require(z["temperature_K"].shape == (5, layers+1) and z["temperature_response"].shape == (layers+1, 3)
                and np.array_equal(z["parameters"][0], data["parameters"]), "Different physical response")
    require((data["schema"], data["layers"]) in (("exojax.p8-matched/1", 32), (SCHEMA, layers)),
            "Unknown response summary")
    archive = data["archive"].copy()
    implementation = str(Path(__file__).resolve().relative_to(ROOT))
    digest = pin(__file__)["sha256"]
    require(archive.setdefault(implementation, digest) == digest, "Changed response check")
    return dict(data, schema=SCHEMA, layers=layers, archive=archive,
                scope="Local synthetic recovery on the verified corrected candidate grid.")


def saved(tag):
    receipt = ROOT/(BASE+tag+"_verified.json")
    data = read(receipt)
    checked = response(tag, data)
    if tag in FROZEN:
        require(pin(receipt)["sha256"] == FROZEN[tag], "Changed historical receipt")
    else:
        require(data == checked, "Incorrect grid in the recovery receipt")
    return checked


def layer_review():
    """Report the legacy metadata separately from the actual physical dimensions."""
    rows, archive = [], {}
    for tag, digest in FROZEN.items():
        prefix = BASE+tag
        checked = saved(tag)
        archive[prefix+"_verified.json"] = digest
        for key, value in checked["archive"].items():
            require(archive.setdefault(key, value) == value, "Conflicting receipts")
        original = read(ROOT/(prefix+"_verified.json"))
        physical = read(ROOT/(prefix+"_p7_root.json"))
        rows.append(dict(tag=tag, historical_label=original["layers"], layers=checked["layers"],
                         nodes=len(physical["pressure_nodes_bar"]), masks=[len(t["mask"]) for t in physical["points"]],
                         request=physical["request"]["sha256"], model=checked["model"]))
    return dict(schema="exojax.recovery-grid-audit/1", archive=archive, responses=rows)


def interrupted(tag, archive):
    prefix = BASE+tag
    files = [ROOT/(prefix+"_"+s+".json") for s in ("status", "p7_root", "p7_root_task")]
    task = str(files[-1])
    files.extend(Path(task+s) for s in (".status.json", ".memory.jsonl", ".log", ".resources.txt"))
    status, root, _, stop = map(read, files[:4])
    plan = read(verify(status["plan"]))
    samples = list(map(json.loads, files[4].read_text().splitlines()))
    require(plan["prefix"] == str(ROOT/prefix) and status["status"] == stop["status"] == "failed"
            and status["completed_stages"] == [] and status["active_stage"] == "p7_root"
            and root["points"] == [{"index": 0}] and root["stage"] == "prepare_views" and not root["runs"]
            and "measurements" not in root and root["request"] == plan["requests"]["p7"]
            and stop["task"] == pin(files[2]) and stop["error"] == "ValueError: Memory PSI reached 10 percent"
            and status["active_unit"] == stop["service_unit"] and samples and
            all(v["service"]["path"].endswith("/"+stop["service_unit"]) for v in samples), "Unexpected stop")
    peaks = {}
    for key in ("service", "parent"):
        peaks[key] = max(v[key]["pressure"]["some_avg10"] for v in samples)
        require(all(v[key]["events"][k] == samples[0][key]["events"][k] for k in ("oom", "oom_kill")
                    for v in samples), "Out of memory event")
    require(max(peaks.values()) >= plan["pressure_stop_percent"] == 10., "Missing pressure stop")
    for item in [status["plan"], *plan["inputs"], *map(pin, files)]:
        name = str(verify(item).relative_to(ROOT))
        require(archive.setdefault(name, item["sha256"]) == item["sha256"], "Changed source")
    return dict(tag=tag, stage=root["stage"], peak_percent=peaks, elapsed_s=stop["elapsed_seconds"],
                measured_points=0, request=root["request"]["sha256"])


def compare(tag):
    """Match every plan and control field, including the resource limits."""
    a, b = [read(ROOT/(BASE+t+"_plan.json")) for t in (tag, tag+"_retry")]
    old, new = a["requests"]["p7"], b["requests"]["p7"]
    require(old["sha256"] == new["sha256"] and read(verify(old)) == read(verify(new)), "Changed request")
    aliases = {old["path"]: new, a["control"]["path"]: b["control"]}

    def rename(items):
        return [aliases.get(v["path"], v) for v in items]

    before, after = (read(verify(p["control"])) for p in (a, b))
    require(before["controls_passed"] and after == dict(before, inputs=rename(before["inputs"])),
            "Changed validation")
    require(b == dict(a, service_unit=a["service_unit"].replace(".service", "-retry.service"),
                      prefix=a["prefix"]+"_retry", inputs=rename(a["inputs"]), requests={"p7": new},
                      control=b["control"]), "Changed physical plan")


def advance(mode, count, repeats):
    require(0 <= count <= 48 and repeats and all(0 <= i <= count for i in repeats), "Invalid retry list")
    archive = {str(Path(__file__).resolve().relative_to(ROOT)): pin(__file__)["sha256"]}
    stops, tags, aliases = [], {}, {}
    for i, attempts in sorted(Counter(repeats).items()):
        original = tag = f"recovery_2026_12_15_{N}_{i}"
        for _ in range(attempts):
            stops.append(interrupted(tag, archive))
            tag += "_retry"
        tags[original] = tag
        for item in ("p7_request", "p7_root", "p7", "verified"):
            aliases[BASE+original+"_"+item+".json"] = BASE+tag+"_"+item+".json"

    class Files(type(ROOT)):
        def __truediv__(self, key):
            return ROOT/aliases.get(key, key)

    for i in range(count):
        original = f"recovery_2026_12_15_{N}_{i}"
        tag = tags.get(original, original)
        if tag in FROZEN or (ROOT/(BASE+tag+"_verified.json")).exists():
            saved(tag)

    def redirect(operation, review=False):
        def call():
            name = tags.get(CHECKS.TAG, CHECKS.TAG)
            with patch.multiple(CHECKS, TAG=name, PREFIX=BASE+name):
                data = operation()
            if not review:
                return data
            checked = response(name, data)
            # Replay compares the first three cached receipts to their original generator.
            return data if name in FROZEN else checked
        return call

    with patch.object(fit, "ROOT", Files(ROOT)), patch.multiple(
            CHECKS, prepare=redirect(CHECKS.prepare), review=redirect(CHECKS.review, review=True)):
        result = fit.advance(mode, count)
    for stop in stops:
        compare(stop["tag"])
    if result.get("status") == "complete":
        result["historical_layer_labels"] = layer_review()["responses"]
        for name, digest in archive.items():
            require(result["archive"].setdefault(name, digest) == digest, "Inconsistent retry")
    result["stops"] = stops
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "review"))
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--repeat", type=int, action="append", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    require(not args.output or args.mode == "review", "Final review required")
    report = advance(args.mode, args.count, args.repeat)
    if args.output:
        with args.output.open("x") as file:
            print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False), file=file)
    print({k: v for k, v in report.items() if k in ("prepared", "tag", "status", "passed", "stops")})
