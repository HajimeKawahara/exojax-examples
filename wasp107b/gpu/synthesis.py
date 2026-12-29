"""Check the evidence behind a scoped decision without reopening an observation."""
from collections import Counter
from datetime import datetime
import csv
import json
import os
from pathlib import Path

import numpy as np
import yaml
from mceg.check import check_contract
from mceg.trial import verify
from provenance import ROOT, ticket
from trial import STORE


def read(name):
    return json.loads((ROOT / name).read_text())


def record(name, part):
    return json.loads((STORE / "trials" / ticket(ROOT / name) / f"{part}.json").read_text())


def timeline():
    rows = {}
    for job in ("score", "visitIndex", "visitSOSS", "visitArchive"):
        access = read(job + "/access.json")
        if job == "score":
            ids = {"G395H": (access["trial"], access["gate"])}
            assert access["test"] == ticket(ROOT / job)
        else:
            ids = {k: (v["registration"]["trial"], v["gate"]["trial"])
                   for k, v in access["verified"].items()}
            assert access["trial"] == ticket(ROOT / job)
        start = record(job, "start")
        opened = datetime.fromisoformat(access["first_access_utc"])
        assert datetime.fromisoformat(start["started_at"]) <= opened
        assert opened <= datetime.fromisoformat(record(job, "finish")["finished_at"])
        for band, pair in ids.items():
            reg, gate = ("register", "gate") if band == "G395H" else ("reg" + band, "gate" + band)
            assert pair == (ticket(ROOT / reg), ticket(ROOT / gate))
            assert pair[0] in {p["trial_id"] for p in record(gate, "start")["parents"]}
            assert set(pair) <= {p["trial_id"] for p in start["parents"]}
            assert record(reg, "finish")["finished_at"] <= record(gate, "start")["started_at"]
            assert record(gate, "finish")["finished_at"] <= start["started_at"]
            rows.setdefault(band, dict(registration=pair[0], gate=pair[1]))[job] = opened.isoformat()
    assert set(rows) == {"G395H", "SOSS", "F322W2", "F444W", "MIRI"}
    for band in ("F322W2", "F444W", "MIRI"):
        assert rows[band]["visitIndex"] < rows[band]["visitArchive"]
    return rows


def assessments():
    path = Path("mceg/gpu.yaml")
    support = {}
    for entry in yaml.safe_load(path.read_text())["assessments"]:
        audit = check_contract(path, assessment_id=entry["id"], root=Path("."), require_handling=True)
        checks = {v["name"]: v["status"] for v in audit["checks"]}
        expected = dict(supported="PASS", contradicted="FAIL", unknown="UNKNOWN")
        assert checks.pop("recorded_support") == expected[entry["status"]]
        assert "handling_coverage" in checks and set(checks.values()) == {"PASS"}, checks
        support[entry["claim"]] = entry["status"]
    return support


def inventory(out, audit, excluded):
    lineage = read(audit + "/lineage.json")
    assert verify(ticket(ROOT / audit), store=STORE, work=".")["status"] == "PASS"
    successful, omitted, tests = set(), set(), set()
    for path in ROOT.glob("*/ticket"):
        if path.parent == out.parent:
            continue
        name = path.parent.name
        start, end = record(name, "start"), record(name, "finish")
        assert start["study"] == "wasp107b.gpu" and start["settings"]["job"] == name
        if start["settings"]["stage"] == "test":
            tests.add(name)
        if end["execution"] != "completed":
            omitted.add(name)
            continue
        assert end["input_check"] == "matched" and end["capture"] == "complete"
        if name != audit:
            row = lineage[ticket(path.parent)]
            assert row["job"] == name and row["integrity"] == "PASS"
        successful.add(name)
    assert tests == {"score", "visitSOSS", "visitArchive"}
    assert omitted == set(excluded) and set(excluded.values()) <= successful
    return dict(completed=len(successful), excluded=excluded, audit=ticket(ROOT / audit))


def outcomes():
    g = read("score/scores.json")["targets"]
    assert read("register/rules.json")["valid"]
    assert all(v["result"] == "inconclusive" and v["flags"]["controls"] for v in g.values())
    fits = read("witness/points.json")["correlated"]
    limits = {}
    for gas, pair in (("CO", "uniform-COcap"), ("CH4", "CH4step-CH4sector")):
        assert all(fits["states"][k]["ok"] for k in pair.split("-"))
        p = read("oracle/power.json")[gas][pair]
        ceiling = max(v["hi"] for v in p["envelope_mc"].values())
        r = read("repeat/requirements.json")[gas]["free_levels"]
        count = r["test"]["design"]
        assert count >= r["visits_protected"]
        check = r["test"]["checks"][str(count)]
        floor = min(v["lo"] for v in check["alternative"].values())
        size = max(v["hi"] for v in check["null"].values())
        assert ceiling < .8 <= floor and size <= .002
        limits[gas] = dict(pair=pair, registered=g[gas]["result"],
                           power=fits["pairs"][gas]["power"], favorable_upper=ceiling,
                           independent_equivalents=count, size_upper=size, power_lower=floor)
    other = read("visitArchive/scores.json") | read("visitSOSS/scores.json")
    miri = other["MIRI"]["primary"]
    assert miri["controls"] and miri["stats"][0] > miri["limit"][0]
    assert miri["calibration"]["forecast"]["size"]["hi"] <= .0005
    tests = {k: v["primary"]["result"] for k, v in other.items()}
    assert tests == dict(F322W2="inconclusive", F444W="inconclusive", SOSS="unstable", MIRI="reject")
    scale = miri["ppm_factor"][0]
    return dict(G395H=limits, independent=tests, MIRI=dict(
        measurement_ppm=miri["stats"][0]*scale, reject_above_ppm=miri["limit"][0]*scale,
        predicted_ppm=[v[0]*scale for v in miri["preferred"]]))


def physics():
    model = read("fewGases/models.json")["all_plusCO"]
    test = model["residuals"]
    assert test["joint"]["ok"] and test["fwer"]["lo"]>.05
    assert all(d[k]["ok"] for d in test["detectors"].values() for k in ("coverage90","deviance"))
    assert read("holdFew/validation.json")["nonlinear"]["pass"]
    p = np.load(ROOT/"fewGases/fits.npz")["all_plusCO_p"]
    fit = dict(temperature_K=p[1], depth_1bar_ppm=p[0], grey_log_mmr=p[2], Q=model["cost"],
               log_vmr=dict(zip(("H2O","CO2","CO","SO2"),p[[3,4,5,7]])), search_p=test["peak"]["p"])
    info = read("isoInfo/information.json")["correlated"]
    gains = {k:(info["means"][k]["sigma"]/info["native"][k]["sigma"])**2
             for k in ("T_mbar_K","H2O","CO2","CO","SO2","CH4")}
    assert min(gains.values())>1.
    external = read("jointAudit/residuals.json")["correlated_uniform"]["regions"]
    tails = {k:external[k]["tail"]["hi"] for k in ("SOSS","MIRI")}
    assert max(tails.values())<.05
    with (ROOT/"oddsTable/odds.csv").open() as f:
        odds = {r["data"]+"_"+r["gas"]:dict(log_BF=float(r["log_bf"]), replicated=r["replicated"]=="True")
                for r in csv.DictReader(f) if r["floor"]=="-12" and r["data"] in ("FIREFLy","means","native")}
    assert len(odds)==6 and all(r["replicated"] for r in odds.values())
    extra = {gas:odds["native_"+gas]["log_BF"]-odds["means_"+gas]["log_BF"] for gas in ("CO","CH4")}
    assert extra["CO"] > 0 > extra["CH4"]
    compact = read("compact/compression.json")["balanceAllUniform_means-12"]["uniform"]
    for gas in extra:
        assert abs(compact["2"]["log_bf"][gas]-odds["native_"+gas]["log_BF"]) < .16
    divergences = {n:x["kl"] for n,x in compact.items()}
    assert divergences["15"] < .025 < divergences["2"]
    return dict(representative_G395H=fit, local_information_gain=gains,
                grey_uniform_log_BF=odds, extra_log_BF=extra,
                KL_native_to_means_plus_contrasts_nat=divergences, joint_residual_scan_upper95=tails)


if __name__ == "__main__":
    output = Path(os.environ["MCEG_RESULT"])
    spec = json.loads(Path("mceg/decision.json").read_text())
    trials = inventory(output, spec["audit"], spec["excluded"])
    support = assessments()
    for claim, status in spec["requires"].items():
        assert support[claim] == status, claim
    review = dict(decision=spec["decision"], scores=outcomes(), diagnostics=physics(), access=timeline(),
                  trials=trials, assessments=support)
    output.with_name("decision.json").write_text(json.dumps(review, indent=2) + "\n")
    metrics = {k: dict(value=v, unit="claims") for k, v in Counter(support.values()).items()}
    metrics["completed"] = dict(value=trials["completed"], unit="prior trials")
    output.write_text(json.dumps(dict(summary=spec["summary"], metrics=metrics)))
