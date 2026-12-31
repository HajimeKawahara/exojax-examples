"""Enforce study decisions, per-visit registrations and exactly one attempt."""
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
from importlib.util import find_spec
import json
import os
from pathlib import Path
import subprocess
import sys
import yaml

from mceg.trial import verify
from trial import STORE, WORK, digest, read

STUDY = Path("mceg/studies/survey.yaml")
REGISTER = Path("mceg/evidence/registration11.json")
LEDGER = WORK / "first-access.json"
DECISIONS = {"sample/cohort": ("intake11", "hatp11b_only"),
             "sampling/estimator": ("contrast11", "helmert"),
             "prediction/release": ("release11", "score_once")}
ROLES = dict(G1="04105002001", G2="04105001001", S="05924001001", M="02950003001")
REQUIRED = ("independence", "extraction", "gas_grid", "integration", "access_tests",
            "calibration", "false_alarms", "power", "replication", "support")
SCRIPTS = ("gate", "release", "predict", "contrast", "intake", "acquire", "exposure",
           "system", "photometry", "depth", "atmosphere", "response", "pack",
           "likelihood", "trial", "forecast", "power", "injections")


def require(condition, why):
    if not condition:
        raise PermissionError(why)


def environment():
    """Fingerprint external solver sources and packages without any visit data."""
    exo = Path(next(iter(find_spec("exojax").submodule_search_locations)))
    depot = Path(next(iter(find_spec("methods").submodule_search_locations)))
    files = {str(p.relative_to(exo)):digest(p) for p in sorted(exo.rglob("*.py"))}
    methods = ("shared_evidence/integrals.py","photon_weighted_response/photon_response.py",
               "proposal_coverage/coverage_check.py")
    packages = ("mceg","jax","jaxlib","numpy","scipy","astropy","batman-package","requests",
                "nautilus-sampler","scikit-learn","hitran-api","h5py","pyyaml")
    return dict(python=sys.version, packages={k:version(k) for k in packages},
                exojax_sources=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest(),
                source_count=len(files),exodepot={k:digest(depot/k) for k in methods},
                precision={k:os.environ.get(k) for k in ("JAX_ENABLE_X64","JAX_DEFAULT_MATMUL_PRECISION")})


def selected():
    for point, (contract, action) in DECISIONS.items():
        cmd = [sys.executable, "-IB", "-m", "mceg", "state", str(STUDY),
               "--require-decision", point, "--json"]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        require(proc.returncode == 0, "Missing or invalid decision "+point)
        state = json.loads(proc.stdout)
        require(state["id"] == "jwst.transmission.survey" and not state["invalid"], "Wrong study")
        goal, name = point.split("/")
        g, = [v for v in state["goals"] if v["id"] == goal]
        choice, = [v for v in g["decision_points"] if v["id"] == name]
        path = f"mceg/contracts/{contract}.yaml"
        require(choice["status"] == "recorded" and choice["record"] ==
                dict(contract=path, revision="1", timing="contemporaneous"), "Wrong decision record")
        record = yaml.safe_load(Path(path).read_text())
        decision, = [v for v in record["decisions"] if v["id"] == name and v["revision"] == "1"]
        require(decision["selected"] == action, "Access not selected by "+point)
        if name == "release":
            pins = {a["source"]:a["sha256"] for e in record["evidence"] for a in e["artifacts"]}
            require(pins.get(str(REGISTER)) == digest(REGISTER), "Unbound forecast registration")


def validate(record):
    require(record["role"] == "G2" and record["visit"] == ROLES["G2"], "Wrong reserved observation")
    name = record["job"]
    require(name.isalnum(), "Invalid forecast address")
    root = WORK / name
    tid = (root / "ticket").read_text().split(".")[0]
    require(tid == record["trial"], "Trial substitution")
    check = verify(tid, store=STORE, work=Path.cwd())
    require(check["status"] == "PASS" and check["state"] == "closed" and
            check["finish"]["execution"] == "completed", "Unverified forecast trial")
    paths = set()
    for item in check["files"]:
        path = Path(item["source"])
        require(not path.is_symlink() and digest(path) == item["expected_sha256"], f"Changed {path}")
        paths.add(path)
    needed = {Path("hatp11b") / (k+".py") for k in SCRIPTS}
    needed.update(Path("hatp11b") / k for k in ("protocol.md", "design.md", "eligibility.md"))
    needed.update([root / "freeze.json", root / "forecast.npz", root / "power.json",
                   root / "checks.json", WORK / "design1/design.json", WORK / "design1/nominal.npz"])
    require(needed <= paths, "Unregistered forecast dependencies")
    require(record["freeze"] == digest(root / "freeze.json"), "Different prediction lock")
    freeze = read(root / "freeze.json")
    require(freeze["environment"] == environment(), "Changed computational environment")
    design = read(WORK / "design1/design.json")
    require(freeze["design"] == digest(WORK / "design1/design.json") and
            freeze["visits"] == record["visits"] == design["visits"], "Inconsistent visit registrations")
    for role, visit in ROLES.items():
        path = WORK / "design1" / (role+".json")
        require(path in paths and digest(path) == freeze["visits"][role], "Changed visit "+role)
        r = read(path)
        catalog = WORK / "intake1" / (role+".json")
        require(r["role"] == role and r["catalog"]["visit"] == visit and catalog in paths and
                digest(catalog) == r["catalog"]["catalog_sha256"], "Changed catalog "+role)
        if role == "G2":
            require(r["reserved"] is True and r["based_on"] == freeze["visits"]["G1"] and
                    r["nominal_sha256"] == digest(WORK / "design1/nominal.npz"), "Changed G2 design")
        else:
            for address, pin in r["files"].items():
                file = WORK / address
                require(not file.is_symlink() and digest(file) == pin, "Changed extraction "+role)
    for address, pin in freeze["files"].items():
        path = Path(address)
        require(path in paths and digest(path) == pin, "Unverified dependency "+address)
    require(freeze["forecast"] == digest(root / "forecast.npz") and
            freeze["power"] == digest(root / "power.json") and
            freeze["checks"] == digest(root / "checks.json"), "Changed release evidence")
    return root, freeze


def preflight():
    require(not os.path.lexists(LEDGER), "A first attempt already exists")
    selected()
    record = read(REGISTER)
    root, freeze = validate(record)
    require(record["action"] == freeze["action"] == "score_once", "Release held")
    checks = read(root / "checks.json")
    require(all(checks.get(k) is True for k in REQUIRED), "Missing or failed prerequisite")
    require(read(root / "power.json")["passed"] is True, "Unqualified calibration")
    return root, freeze


def once(out, consume):
    root, freeze = preflight()
    event = dict(time=datetime.now(timezone.utc).isoformat(), visit=ROLES["G2"],
                 registration=digest(REGISTER), forecast=freeze["forecast"], destination=str(out))
    # The file and its directory must be durable before the loader is invoked.
    with LEDGER.open("x") as stream:
        print(json.dumps(event), file=stream, flush=True)
        os.fsync(stream.fileno())
    fd = os.open(LEDGER.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    try:
        result = consume(root, out)
    except BaseException as exc:
        with (out / "failure.json").open("x") as f:
            print(json.dumps(dict(event=event, exception=type(exc).__name__, status="inconclusive")), file=f)
        raise
    return result
