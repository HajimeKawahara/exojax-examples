"""Read the next RCE checks from MCEG, without importing the numerical provider."""

import argparse
import json
from pathlib import Path

from mceg import decision_basis_digest, load_contract, mathematical_model_digest
from mceg.audit import audit_references
from mceg.check import integrity_checks, source_audit
from mceg.decisions import decision_basis_checks, decision_records
from mceg.equation_checks import equation_checks
from mceg.handling import assessment_handling
from mceg.readiness import check_readiness
from mceg.tracking import Inventory, Tracking, check_tracking
from mceg.validator import read_document


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "mceg/studies/wasp18b"


def measurement_maps(contract):
    """Include nested study records and leave external inputs to their own checks."""
    return {a.source for evidence in contract.evidence for a in evidence.artifacts
            if a.source.endswith(".json") and (ROOT / a.source).resolve().is_relative_to(STUDY)}


def audit_archives(paths, root=None):
    """Check public measurement hashes against files in the chosen research tree."""
    root = ROOT if root is None else Path(root).resolve()
    directory = STUDY if root == ROOT else root / STUDY.relative_to(ROOT)
    files, issues = {}, []
    for path in sorted(paths):
        try:
            report = audit_references(ROOT / path, maps=["/archive"], root=root,
                                      artifact_locations=directory / "artifact-locations.yaml")
        except (OSError, ValueError) as exc:
            files[path] = dict(status="FAIL", count=0)
            issues.append(dict(record=path, check="archive", status="FAIL", message=str(exc)))
            continue
        files[path] = dict(status=report["status"], count=len(report["files"]))
        bad = [dict(record=path, **f) for f in report["files"] if f["status"] != "PASS"]
        if report["status"] != "PASS" and not bad:
            bad.append(dict(record=path, check="archive", status=report["status"]))
        issues.extend(bad)
    return files, issues


def link_follow_ups(work, inputs, support):
    """Resolve study references without promoting related tests to requirements."""
    issues = []
    for row in work:
        row["requires"] = {key: support.get((row["contract"], key)) for key in row["requires"]}
        row["sources"] = {path: inputs.get(path, []) for path in row["sources"]}
        for field in ("requires", "sources"):
            for key, value in row[field].items():
                if not value:
                    issues.append(dict(record=row["follow_up"], check=field, status="FAIL", reference=key))
    return issues


def traces(contract, source, plan):
    """Keep a model revision, its adoption and the measurements that tested it together."""
    subjects = {s.id: s for s in contract.subjects}
    contexts = {c.id: c for c in contract.contexts}
    claims = {(c.id, c.revision): c for c in contract.claims}
    evidence = {e.id: [a.source for a in e.artifacts] for e in contract.evidence}
    reviews = {e.id: [r.model_dump(exclude_none=True) for r in e.reviews] for e in contract.evidence}
    for model in contract.mathematical_models:
        selected = plan.models.get(model.id)
        records = []
        for a in contract.assessments:
            if not any((p.id, p.revision) == (model.id, model.revision) for p in a.mathematical_model_pins):
                continue
            implementation = subjects[a.subject].implementation
            claim = claims[a.claim, a.claim_revision]
            records.append(dict(assessment=a.id, status=a.status, subject=a.subject, context=a.context,
                                claim=claim.model_dump(include={"id", "revision", "kind", "scope", "statement"}),
                                sha256=decision_basis_digest(contract, "assessment", a.id),
                                reasons=a.reasons, method=a.method.description,
                                implementation=implementation.revision, entry_points=implementation.entry_points,
                                evidence={name: evidence[name] for name in a.evidence},
                                reviews={name: reviews[name] for name in a.evidence if reviews[name]}))
        yield dict(model=model.id, revision=model.revision, scope=model.scope, contract=source,
                   sha256=mathematical_model_digest(contract, model.id, model.revision), records=records,
                   selected_files={r["subject"]: subjects[r["subject"]].selected_files for r in records},
                   contexts={r["context"]: contexts[r["context"]].model_dump(
                       mode="json", include={"scope", "settings"}) for r in records},
                   adoption=selected.adoption if selected and selected.model
                   and selected.model.revision == model.revision else None)


def worklist(report, use):
    """Resolve an intended use to open checks in its own contract."""
    item = report["requirements"][use]
    actions = [row for row in report["investigations"]
               if row["contract"] == item["contract"] and row["assessment"] in item["blocked"]]
    waiting = {row["follow_up"]: sorted(key for key, status in row["requires"].items() if status != "supported")
               for row in actions}
    available = [] if report["issues"] else [key for key, missing in waiting.items() if not missing]
    decisions = [d for d in report["decisions"]
                 if d["contract"] == item["contract"] and set(d["basis"]).intersection(item["required"])]
    models = []
    for trace in report["traces"]:
        if trace["contract"] != item["contract"]:
            continue
        matches = {r["assessment"]: r["claim"] for r in trace["records"] if r["assessment"] in item["required"]}
        if matches:
            models.append(dict(model=trace["model"], revision=trace["revision"], sha256=trace["sha256"],
                               tracking=report["models"].get(trace["model"]), claims=matches))
    return dict(use=use, outcome=report["uses"][use], issues=report["issues"],
                next_investigations=available, waiting_on={key: v for key, v in waiting.items() if v},
                requirements=item, models=models, investigations=actions, decisions=decisions)


def summary(report, uses):
    """Show each requested outcome with its exact model revisions and open checks."""
    selected = {key: report["uses"][key] for key in uses or report["uses"]}
    checks = {}
    for key in selected:
        plan = worklist(report, key)
        checks[key] = dict(mode=plan["requirements"]["mode"], blocked=plan["requirements"]["blocked"],
                           models=[{k: m[k] for k in ("model", "revision", "sha256")} for m in plan["models"]],
                           next_investigations=plan["next_investigations"], waiting_on=plan["waiting_on"])
    return dict(uses=selected, checks=checks, issues=report["issues"],
                archived_references=sum(v["count"] for v in report["archive"].values()) if report["archive"] else None)


def model_review(report, name):
    """Connect a model's measurements to use decisions and subsequent checks."""
    matches = [row for row in report["traces"] if row["model"] == name]
    if not matches:
        return None
    keys = {(row["contract"], item["assessment"]) for row in matches for item in row["records"]}

    def related(row, assessments):
        return any((row["contract"], key) in keys for key in assessments)

    return dict(traces=matches, tracking=report["models"].get(name), issues=report["issues"],
                pending=[p for p in report["pending"] if p["model"] == name],
                uses={k: report["uses"][k] for k, r in report["requirements"].items()
                      if related(r, r["required"])},
                decisions=[d for d in report["decisions"] if related(d, d["basis"])],
                investigations=[w for w in report["investigations"] if related(w, [w["assessment"]])],
                resolutions=[r for r in report["resolutions"] if related(r, [r["assessment"]])])


def evidence_checks(contract, evidence, subjects):
    """Check the dependency closure against the already validated contract."""
    audit, traces = source_audit(contract, evidence)
    files, _ = integrity_checks(contract, None, [row["evidence"] for row in traces],
                                ROOT, subject_ids=subjects)
    return [audit, *files]


def decision_checks(contract, item):
    """Include the choice itself and the exact evidence and subjects of its basis."""
    records = decision_records(contract, [item])
    subjects = {r["id"] for r in records if r["kind"] == "subject"}
    if item.subject:
        subjects.add(item.subject)
    evidence = [r["id"] for r in records if r["kind"] == "evidence"]
    return [*evidence_checks(contract, evidence, subjects), *decision_basis_checks(contract, item)]


def review(*, archive=False):
    """Distinguish file drift, open investigations and scientific permission."""
    inventory = Inventory.model_validate(read_document(STUDY / "models.yaml"))
    plan = Tracking.model_validate(read_document(STUDY / "tracking.yaml"))
    tracking = check_tracking(ROOT, inventory, plan, stage="exploration")
    issues = list(tracking["issues"])
    work, uses, files, reports = [], {}, {}, set()
    history, decisions, requirements, models = [], [], {}, []
    inputs, support = {}, {}

    def inspect(name, checks):
        for check in checks:
            if check["name"] != "recorded_support" and check["status"] != "PASS":
                issues.append(dict(record=name, check=check["name"], status=check["status"],
                                   message=check.get("message"), details=check.get("details")))

    for source in inventory.contract_roots:
        path = ROOT / source
        contract = load_contract(path)
        models.extend(traces(contract, source, plan))
        reports.update(measurement_maps(contract))
        evidence = {e.id: e.artifacts for e in contract.evidence}
        for item in contract.assessments:
            if item.kind != "evidence_support":
                raise ValueError(f"Unsupported study assessment {item.id} ({item.kind})")
            inspect(item.id, evidence_checks(contract, item.evidence, {item.subject}))
            inspect(item.id, equation_checks(contract, item, ROOT))
            support[source, item.id] = item.status
            for key in item.evidence:
                for artifact in evidence[key]:
                    inputs.setdefault(artifact.source, []).append(dict(
                        contract=source, assessment=item.id, status=item.status, claim=item.claim,
                        context=item.context, evidence=key, sha256=artifact.sha256,
                        models=[p.model_dump() for p in item.mathematical_model_pins]))
        sources = {key: [a.source for a in files] for key, files in evidence.items()}
        assessments = {a.id: a for a in contract.assessments}
        for item in contract.decisions:
            inspect(item.id, decision_checks(contract, item))
            basis = {}
            for ref in item.basis:
                if ref.kind == "assessment":
                    a = assessments[ref.id]
                    basis[a.id] = dict(status=a.status, sha256=ref.sha256,
                                       subject=a.subject, context=a.context,
                                       models=[p.model_dump() for p in a.mathematical_model_pins],
                                       evidence={key: sources[key] for key in a.evidence})
            decisions.append(dict(contract=source, id=item.id, revision=item.revision, basis=basis,
                                  selected=item.selected, scope=item.scope, reasons=item.reasons,
                                  limitations=item.limitations, reconsider_when=item.reconsider_when))
        tasks = {f.id: f for f in contract.follow_ups}
        for item in contract.follow_up_resolutions:
            history.append(dict(contract=source, follow_up=item.follow_up, evidence=item.evidence,
                                assessment=tasks[item.follow_up].target, conclusion=item.note))
        for row in assessment_handling(contract, contract.assessments):
            if not row["handling_recorded"]:
                issues.append(dict(record=row["assessment"], check="handling"))
            for key in row["open_follow_ups"]:
                work.append(dict(contract=source, assessment=row["assessment"], support=row["recorded_support"],
                                 follow_up=key, action=tasks[key].action, completion=tasks[key].completion,
                                 requires=tasks[key].requires, sources=tasks[key].sources))
    issues.extend(link_follow_ups(work, inputs, support))
    for path in sorted(STUDY.glob("*-use.yaml")):
        result = check_readiness(path, root=ROOT)
        inspect(path.name, result["checks"])
        for item in result["requirements"]:
            inspect(item["assessment"], item["checks"])
        if result["use"] in uses:
            issues.append(dict(record=path.name, check="unique_use", status="FAIL"))
        uses[result["use"]] = result["outcome"]
        source = str((path.parent / result["target"]["contract"]).resolve().relative_to(ROOT))
        blocked = [r["assessment"] for r in result["requirements"] if not r["ready"]]
        requirements[result["use"]] = dict(
            purpose=result["purpose"], mode=result["mode"], manifest=path.name,
            contract=source, entry_point=result["target"]["entry_point"],
            required=[r["assessment"] for r in result["requirements"]], blocked=blocked,
            follow_ups=[w["follow_up"] for w in work if w["contract"] == source and w["assessment"] in blocked])
    if archive:
        files, errors = audit_archives(reports, None if archive is True else archive)
        issues.extend(errors)
    return dict(status=tracking["status"] if not issues else "FAIL",
                models={m["id"]: m["state"] for m in tracking["models"]}, issues=issues,
                archive=files, uses=uses, requirements=requirements, traces=models,
                pending=[dict(model=k, action=m.next_review) for k, m in plan.models.items() if m.next_review],
                investigations=work, resolutions=history, decisions=decisions)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", nargs="?", type=Path, const=ROOT, metavar="ROOT",
                        help="Verify private files under the given research root (default: this example)")
    parser.add_argument("--summary", action="store_true", help="Summarize all uses or the ones named by --require")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--require", action="append", default=[],
                        help="Check one use. Repeat to require all named uses in their own scopes.")
    target.add_argument("--plan", help="Show open actions and completion criteria for one use")
    target.add_argument("--model", help="Trace one model to its assessments, implementations and artifacts")
    args = parser.parse_args(argv)
    if args.summary and (args.model or args.plan):
        parser.error("Use --summary alone or with --require")
    report = review(archive=args.archive)
    for name in [args.plan] if args.plan else args.require:
        if name not in report["uses"]:
            parser.error(f"Unknown study use {name!r}. Available uses are {', '.join(sorted(report['uses']))}")
    if args.plan:
        report = worklist(report, args.plan)
    elif args.model:
        report = model_review(report, args.model)
        if report is None:
            parser.error(f"Model not found in the study: {args.model}")
    elif args.summary:
        report = summary(report, args.require)
    print(json.dumps(report, sort_keys=True, indent=2))
    if report["issues"]:
        raise SystemExit(2)
    if any(report["uses"][key] not in ("requirements_met", "exploration_permitted") for key in args.require):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
