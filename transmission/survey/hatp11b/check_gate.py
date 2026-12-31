"""Exercise the real state CLI and trial verifier in isolated synthetic work trees."""
from contextlib import chdir
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import yaml
from mceg.trial import begin, finish

import gate
from trial import WORK, STORE, OUT, read, save, digest


def tree(source, test):
    for name in ("mceg/contracts", "mceg/evidence", "mceg/studies", "hatp11b", WORK / "design1",
                 WORK / "intake1", WORK / "mock", WORK / "output"):
        Path(name).mkdir(parents=True, exist_ok=True)
    study = yaml.safe_load((source/gate.STUDY).read_text())
    study["goals"] = [x for x in study["goals"] if x["id"] in ("sample","sampling","prediction")]
    for goal in study["goals"]:
        goal.pop("selection", None)
        goal.pop("progress", None)
        if "protocol" in goal:
            shutil.copy(source / goal["protocol"], goal["protocol"])
    study["question"] = "Synthetic gate test only. Can the fixture be consumed once?"
    for name in ("intake11","contrast11"):
        path = Path(f"mceg/contracts/{name}.yaml")
        shutil.copy(source/path, path)
        contract = yaml.safe_load(path.read_text())
        for e in contract["evidence"]:
            for p in e["sources"]:
                shutil.copy(source/p, p)
        g = next(g for g in study["goals"] if g["id"] == ("sample" if name=="intake11" else "sampling"))
        template = yaml.safe_load((source/gate.STUDY).read_text())
        original = next(z for z in template["goals"] if z["id"] == g["id"])
        g["progress"] = [z for z in original["progress"] if z["assessment"] == name]
    pred = study["goals"][-1]
    pred["decision_points"][0].pop("record", None)
    gate.STUDY.write_text(yaml.safe_dump(study))
    for filename in [k+".py" for k in gate.SCRIPTS]+["design.md","eligibility.md","protocol.md"]:
        path = Path("hatp11b") / filename
        if not path.exists():
            path.write_text("Synthetic file only\n")
    design = WORK / "design1"
    (design / "nominal.npz").write_text("Synthetic design")
    pins = {}
    for role, visit in gate.ROLES.items():
        catalog = WORK / "intake1" / (role+".json")
        save(catalog, {"fixture":role})
        record = dict(role=role, catalog=dict(visit=visit, catalog_sha256=digest(catalog)), files={})
        if role == "G2":
            record.update(reserved=True, based_on=pins["G1"], nominal_sha256=digest(design / "nominal.npz"))
        file = design / (role+".json")
        save(file, record)
        pins[role] = digest(file)
    save(design / "design.json", {"visits":pins})
    root = WORK / "mock"
    names = ("forecast.npz", "freeze.json", "power.json", "checks.json")
    inputs = [str(p) for d in [design, WORK/"intake1", Path("hatp11b")] for p in d.iterdir()]
    plan = dict(study="synthetic.gate", scope="Synthetic fixture, no observations.",
                command="python -B hatp11b/check_gate.py", settings=dict(synthetic=True),
                inputs=inputs, expected_outputs=[str(root / name) for name in names])
    ticket = begin(plan, work=Path.cwd(), store=STORE)
    (root / "ticket").write_text(ticket)
    (root / "forecast.npz").write_text("Synthetic forecast")
    checks = dict.fromkeys(gate.REQUIRED, True)
    checks["power"] = test != "underpowered"
    save(root / "checks.json", checks)
    save(root / "power.json", dict(passed=checks["power"]))
    save(root / "freeze.json", dict(design=digest(design/"design.json"), visits=pins, files={},
        forecast=digest(root/"forecast.npz"), checks=digest(root/"checks.json"),
        power=digest(root/"power.json"), action="score_once",
        environment={} if test == "environment" else gate.environment()))
    finish(ticket, dict(execution="completed", exit_code=0, summary="Synthetic data only"),
           work=Path.cwd(), store=STORE)
    if test == "pending":
        return
    registration = dict(role="G2", visit=gate.ROLES["G2"], visits=pins, job="mock",
                        trial=ticket.split(".")[0], freeze=digest(root / "freeze.json"), action="score_once")
    if test == "wrong_visit":
        registration["visit"] = gate.ROLES["G1"]
    save(gate.REGISTER, registration)
    path = Path("mceg/contracts/release11.yaml")
    raw = Path("mceg/contracts/contrast11.yaml").read_text().replace("contrast11","release11")
    mock = yaml.safe_load(raw.replace("evidence/release11.json", "evidence/contrast11.json"))
    mock["model"]["name"] = "Synthetic fixture only"
    evidence = mock["evidence"][0]
    evidence["sources"].append(str(gate.REGISTER))
    evidence["artifacts"].append(dict(source=str(gate.REGISTER), sha256=digest(gate.REGISTER)))
    decision, = mock.pop("decisions")
    path.write_text(yaml.safe_dump(mock))
    basis = json.loads(subprocess.check_output([sys.executable, "-IB", "-m", "mceg", "evidence",
                                                "basis", str(path), "release11"]))
    choice = "defer" if test == "hold" else "score_once"
    decision.update(id="release", basis=basis["basis"], selected=choice,
                    question="Open a synthetic fixture once?", options=[
                        dict(id=k,description="Synthetic "+k) for k in ["score_once","defer"]])
    mock["decisions"] = [decision]
    path.write_text(yaml.safe_dump(mock))
    pred["progress"] = [dict(contract=str(path), claim="release11@1", subject=basis["subject"],
        context=basis["context"], assessment="release11", assessment_sha256=basis["basis"][0]["sha256"],
        reason="Synthetic fixture")]
    pred["decision_points"][0]["record"] = dict(contract=str(path), revision="1", timing="contemporaneous")
    gate.STUDY.write_text(yaml.safe_dump(study))
    if test == "unregistered":
        gate.REGISTER.rename("unregistered")
    if test == "tampered":
        (root/"forecast.npz").write_text("Changed fixture")
    if test == "code":
        Path("hatp11b/predict.py").write_text("Changed fixture")
    if test == "catalog":
        (WORK/"intake1/G2.json").write_text("{}")


def check():
    results = {}
    source = Path.cwd()
    for test in ("success", "pending", "unregistered", "wrong_visit", "tampered", "code",
                 "catalog", "environment", "hold", "underpowered", "failed_read"):
        with tempfile.TemporaryDirectory(dir=OUT) as scratch, chdir(scratch):
            tree(source, test)
            calls = []
            def consume(root, out):
                assert gate.LEDGER.exists() and read(gate.LEDGER)["visit"] == gate.ROLES["G2"]
                calls.append(1)
                if test == "failed_read":
                    raise EOFError("Synthetic failure")
                return True
            denied = []
            for i in range(2):
                try:
                    gate.once(WORK/"output", consume)
                    assert test == "success" and i == 0
                except (PermissionError, FileNotFoundError, ValueError) as exc:
                    if test in ("success", "failed_read") and i == 0:
                        raise
                    denied.append(type(exc).__name__+" "+str(exc)[:90])
                except EOFError:
                    assert test == "failed_read" and i == 0 and (WORK/"output/failure.json").exists()
            assert len(calls) == int(test in ("success", "failed_read"))
            assert len(denied) == 2-len(calls)
            results[test] = dict(calls=len(calls), denied=denied)
            print(test, results[test])
    save(OUT / "gate.json", results)


if __name__ == "__main__":
    check()
