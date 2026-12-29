"""Check the new MCEG trial lineage, including locally mounted external inputs."""
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
from urllib.parse import urlsplit, unquote

from mceg.trial import verify
from trial import STORE, digest

ROOT = Path("work/gpu")


def ticket(path):
    return (path/"ticket").read_text().strip().split(".")[0]


def verified(path, stage):
    """Require both MCEG integrity and unchanged working files at the access gate."""
    key = ticket(path)
    audit = verify(key, store=STORE, work=".")
    assert audit["status"] == "PASS" and audit["state"] == "closed"
    start = json.loads((STORE/"trials"/key/"start.json").read_text())
    end = audit["finish"]
    assert start["study"] == "wasp107b.gpu" and start["settings"]["stage"] == stage
    assert end["execution"] == "completed" and end["input_check"] == "matched"
    assert end["capture"] == "complete" and not audit["parent_issues"]
    for source,pin in (start["inputs"] | end["outputs"]).items():
        assert digest(source) == pin, source
    return dict(trial=key, finish=end["finished_at"], status="PASS")


@lru_cache
def local(uri):
    location = urlsplit(uri)
    assert location.scheme == "file" and not location.netloc
    path = Path(unquote(location.path))
    assert path.is_relative_to(Path.home()) and "wasp107b-reserved" not in path.parts
    return digest(path)


def lineage(names):
    checked = {}
    def inspect(key):
        if key in checked:
            return
        start = json.loads((STORE/"trials"/key/"start.json").read_text())
        assert start["study"] == "wasp107b.gpu"
        audit = verify(key,store=STORE,work=".")
        assert audit["state"]=="closed" and not audit["parent_issues"]
        finish = audit["finish"]
        # The CO2 retry names the failed reader for provenance. No data came from it.
        failed_reader = key == ticket(ROOT/"dbCO2")
        if failed_reader:
            assert finish["execution"]=="failed" and not finish["outputs"]
        else:
            assert finish["execution"]=="completed" and finish["capture"]=="complete"
        assert finish["input_check"]=="matched"
        for row in audit["files"]:
            if row["group"] == "external_inputs":
                assert local(row["source"]) == row["expected_sha256"]
            else:
                assert row["status"]=="PASS",row
        checked[key] = dict(job=start["settings"]["job"], mceg=audit["status"],
                            local_checks=len(start["external_inputs"]),
                            integrity="failed_no_product" if failed_reader else "PASS")
        print(key,checked[key],flush=True)
        # Design already checks the four admitted products and their original
        # finish records. Never open the historical study's object store.
        if key == ticket(ROOT/"design"):
            return
        for parent in start.get("parents",[]):
            inspect(parent["trial_id"])
    for name in names:
        inspect(ticket(ROOT/name))
    return checked


if __name__=="__main__":
    checked = lineage(sys.argv[1:])
    dest = Path(os.environ["MCEG_RESULT"])
    dest.with_name("lineage.json").write_text(json.dumps(checked,indent=2))
    dest.write_text(json.dumps(dict(
        summary="Trial records and local external files verified. Review forecasts before registration.",
        metrics=dict(verified=dict(value=sum(x["integrity"]=="PASS" for x in checked.values()),
                                   unit="trials")))))
