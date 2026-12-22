"""Check the local MCEG store, numerical provenance and input storage policy."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
from importlib.metadata import version
import json
from pathlib import Path
import sys

import pandas as pd
from mceg import trial
from mceg.check import check_contract
from mceg.validator import load_contract

STORE = Path("mceg")
CONTRACT = STORE/"contracts/ishikawa.yaml"
OUT = Path("audit")


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def trials():
    events = trial.list_trials(store=STORE)
    assert not events["invalid"] and not events["open"]
    jobs = {p.read_text().split(".")[0]:p.with_suffix("") for p in Path("work").glob("*.ticket")}
    ends = {r["trial_id"]:r for r in events["events"] if r["event"]=="finish"}
    assert jobs.keys()==ends.keys()

    def verify(tid):
        v = trial.verify(tid,store=STORE,work=jobs[tid])
        end = ends[tid]
        return dict(trial_id=tid,label=jobs[tid].name,execution=end["execution"],capture=end["capture"],
                    input_check=end["input_check"],verification=v["status"],
                    file_issues=sum(r["status"]!="PASS" for r in v["files"]),
                    parent_issues=len(v["parent_issues"]),finish_sha256=end["finish_sha256"])

    with ThreadPoolExecutor(6) as pool:
        rows = []
        for row in pool.map(verify,sorted(ends)):
            rows.append(row)
            if len(rows)%200==0:
                print("Checked",len(rows),flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(OUT/"trials.csv",index=False)
    print(d.groupby(["execution","capture","verification"]).size(),flush=True)
    assert (d.file_issues==0).all() and (d.parent_issues==0).all() and d.input_check.eq("matched").all()
    assert d.verification.eq("PASS").equals(d.capture.eq("complete"))
    assert d[d.execution=="completed"].verification.eq("PASS").all()
    return dict(total=len(d),passed=int(d.verification.eq("PASS").sum()),
                execution=dict(Counter(d.execution)),partial=int(d.capture.eq("partial").sum()),
                invalid=0,open=0,file_issues=0,parent_issues=0)


def storage():
    counts = Counter()
    pins,missing = {},{}
    for s in (STORE/"trials").glob("*/start.json"):
        a = json.loads(s.read_text())
        b = json.loads(s.with_name("finish.json").read_text())
        limit = a.get("max_object_bytes")
        if limit is not None:
            counts[f"limit_{limit}"] += 1
        for kind,rec in [("inputs",a),("outputs",b)]:
            for key,size in rec.get("referenced_"+kind,{}).items():
                assert size>limit
                counts[kind] += 1
                counts[kind+"_bytes"] += size
                h = rec[kind][key]
                if not (STORE/"objects/sha256"/h[:2]/h).exists():
                    missing[h] = size
    counts.update(unique_outside_store=len(missing),unique_bytes_outside_store=sum(missing.values()))
    for ticket in Path("work").glob("*.ticket"):
        tid = ticket.read_text().split(".")[0]
        rec = json.loads((STORE/"trials"/tid/"start.json").read_text())
        for name,pin in rec["inputs"].items():
            p = ticket.with_suffix("")/name
            if p.suffix==".py":
                continue
            if not p.exists():
                assert name not in rec.get("referenced_inputs",{})
                counts["archived_unstaged"] += 1
                continue
            candidates = [Path(name),Path("data/versions")/pin]
            if name.startswith("H2S/"):
                candidates = [Path("data")/tag/name for tag in ("ayt","aytK")]
            assert not p.is_symlink() and any(q.is_file() and p.samefile(q) for q in candidates),p
            stat = p.stat()
            key = stat.st_dev,stat.st_ino
            if key not in pins:
                pins[key] = sha(p)
            assert pins[key]==pin,p
            counts["linked_inputs"] += 1
            counts["linked_logical_bytes"] += stat.st_size
    return dict(counts,independent_staged_copies=0)


def decisions():
    contract = load_contract(CONTRACT)
    rows = []
    for name in sorted({d.id for d in contract.decisions}):
        report = check_contract(CONTRACT,None,root=Path("."),decision_id=name)
        for r in report["checks"]:
            rows.append(dict(decision=name,check=r["name"],status=r["status"],message=r["message"]))
    d = pd.DataFrame(rows)
    d.to_csv(OUT/"decisions.csv",index=False)
    assert d.status.eq("PASS").all()
    cited = {a.source.split("/")[2] for e in contract.evidence for a in e.artifacts
             if a.source.startswith("mceg/trials/") and a.source.endswith("/finish.json")}
    for tid in cited:
        record = json.loads((STORE/"trials"/tid/"finish.json").read_text())
        assert record["capture"]=="complete" and record["execution"]=="completed"
    return dict(decisions=d.decision.nunique(),revisions=len(contract.decisions),checks=len(d),
                directly_cited_trials=len(cited),failed_direct_citations=0,
                claims=len(contract.claims),evidence=len(contract.evidence),
                assessments=dict(Counter(a.status for a in contract.assessments)),contract_sha256=sha(CONTRACT))


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    tasks = {"trials":trials,"storage":storage,"decisions":decisions}
    for key in sys.argv[1:] or tasks:
        result = dict(mceg=version("mceg"),**tasks[key]())
        print(result,flush=True)
        (OUT/(key+".json")).write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
