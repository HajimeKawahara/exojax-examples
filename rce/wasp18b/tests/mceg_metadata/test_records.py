"""Check the WASP-18b evidence using only the inspection environment."""

from pathlib import Path

import sympy as sp
from mceg import load_contract, mathematical_model_digest, to_sympy
from mceg.check import check_contract
from mceg.layout import check_layout
from mceg.readiness import check_readiness
from mceg.tracking import Inventory, Tracking, check_tracking
from mceg.validator import read_document


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "mceg/studies/wasp18b"


def test_declarative_layout():
    reports = check_layout([ROOT])
    assert len(reports) == 1
    assert reports[0]["checks"][0]["status"] == "PASS", reports


def assert_native_review_checks(report, assessment):
    """Local policy: decisive execution reviews need native source/artifact checks.

    A recorded contradiction is a judgment, not a broken record.
    """
    checks = report["checks"]
    if assessment.kind == "evidence_support":
        support = [item["status"] for item in checks if item["name"] == "recorded_support"]
        assert support == [{"supported": "PASS", "contradicted": "FAIL",
                            "unknown": "UNKNOWN"}[assessment.status]]
    failures = [item for item in checks if item["status"] == "FAIL"
                and not (item["name"] == "recorded_support"
                         and assessment.kind == "evidence_support"
                         and assessment.status == "contradicted")]
    assert not failures, failures
    if assessment.kind == "evidence_support" and assessment.status in {"supported", "contradicted"}:
        # These provider judgments require a pinned source and execution record.
        for name in ("selected_files", "artifact_hashes"):
            assert [item["status"] for item in checks if item["name"] == name] == ["PASS"]


def test_study_sources_assessments_and_follow_ups():
    inventory = Inventory.model_validate(read_document(STUDY / "models.yaml"))
    for name in [*inventory.contract_roots, "mceg/contracts/radiative_convective_equilibrium.yaml"]:
        path = ROOT / name
        contract = load_contract(path)
        pending = {item.target for item in contract.follow_ups if item.target_kind == "assessment"}
        for assessment in contract.assessments:
            report = check_contract(
                path, {}, assessment.id, root=ROOT,
                artifact_locations=ROOT / "mceg/artifact-locations.yaml",
            )
            assert_native_review_checks(report, assessment)
            if assessment.status == "unknown":
                assert assessment.id in pending


def test_study_adoption_and_drift():
    inventory = Inventory.model_validate(read_document(STUDY / "models.yaml"))
    data = read_document(STUDY / "tracking.yaml")
    report = check_tracking(ROOT, inventory, Tracking.model_validate(data), stage="exploration")
    assert report["issues"] == []
    current = {row["id"] for row in report["models"] if row["state"] == "current"}
    assert "wasp18b.corrected" in current
    data["models"]["wasp18b.corrected"]["adoption_sha256"] = "0" * 64
    bad = check_tracking(ROOT, inventory, Tracking.model_validate(data), stage="exploration")
    assert bad["status"] == "FAIL"
    assert next(m for m in bad["models"] if m["id"] == "wasp18b.corrected")["state"] == "stale"


def test_planetlib_components_match_imports_and_source():
    path = ROOT / "mceg/contracts/wasp18b_components.yaml"
    contract = load_contract(path)
    lock = read_document(ROOT / "mceg/imports/wasp18b_components.lock.json")
    pins = [entry["model"] for entry in lock["imports"]]
    assert {(m.id, m.revision): mathematical_model_digest(contract, m.id, m.revision)
            for m in contract.mathematical_models} == {
        (pin["id"], pin["revision"]): pin["sha256"] for pin in pins
    }
    report = check_contract(path, {}, "wasp18b.components.pending", root=ROOT)
    assert [(i["name"], i["status"]) for i in report["checks"] if i["status"] != "PASS"] == [
        ("recorded_support", "UNKNOWN")
    ]


def test_shared_entropy_equations_preserve_the_study_definition():
    original = load_contract(STUDY / "contract.yaml")
    shared = load_contract(ROOT / "mceg/contracts/wasp18b_components.yaml")
    rename = dict(zip(sp.symbols("b t w q c r"), sp.symbols("F_base F_top W Q G rate")))
    local = {e.id: to_sympy(e.sympy) for e in original.equations}
    imported = {e.id: to_sympy(e.sympy) for e in shared.equations}
    for name in ("heating", "entropy_capacity", "rate"):
        old = local[name].xreplace(rename)
        new = imported["planetlib.atmosphere.entropy_dynamics." + name]
        assert old.lhs == new.lhs
        assert sp.simplify(old.rhs - new.rhs) == 0


def test_december_does_not_establish_prior_support():
    report = check_readiness(STUDY / "physical-use.yaml", root=ROOT)
    assert not report["ready"] and report["outcome"] == "not_ready"
    assert [(row["assessment"], check["name"], check["status"])
            for row in report["requirements"] for check in row["checks"]
            if check["status"] != "PASS"] == [("corrected_support", "recorded_support", "UNKNOWN")]
