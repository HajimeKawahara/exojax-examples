"""Single-use G395H scoring. Any failure after creation of the access record spends the test."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

from astropy.table import Table
import numpy as np

from falsify import assess
from forecast import ROOT, MODELS
from observations import target_mask
from provenance import verified, ticket
from trial import STORE, digest

EXPECTED = "fe1cda990b806179b1552d5fab15b7299da7b0bc69494f386487e2ca59e09f24"
VISIT = "wasp107b-g395h-transit-0.1.0-r1"


def parse(table,g):
    rows = table[~np.asarray(table["analyst_mask"],bool)]
    np.testing.assert_array_equal(rows["pixel_start"],g["col"])
    y = np.asarray(rows["value"],float)*1.e6
    assert np.isfinite(y).all()
    np.testing.assert_allclose(g["b"]@y,g["u"],atol=2.e-7,rtol=0.)
    return y


def inspect(registration,g):
    audit = verified(registration,"preregister")
    rules = json.loads((registration/"rules.json").read_text())
    assert rules["valid"] and rules["mode"]=="register"
    spec = {}
    for gas,names in MODELS.items():
        x = dict(np.load(registration/(gas+".npz")))
        np.testing.assert_array_equal(x["names"],names)
        np.testing.assert_array_equal(x["mask"],target_mask(g,gas))
        tests = rules["targets"][gas]
        assert all(tests["validation"]["checks"].values())
        np.testing.assert_allclose(x["lo"],tests["design"]["critical"],rtol=0.,atol=0.)
        np.testing.assert_allclose(x["limit"],tests["design"]["support"],rtol=0.,atol=0.)
        assert x["w"].shape==(571,672) if gas=="CO" else x["w"].shape==(90,112)
        spec[gas] = x
    return audit,spec


def evaluate(spec,y):
    return {gas:assess(x,x["w"]@(y[x["mask"]]-x["center"])) for gas,x in spec.items()}


def run(registration,mode):
    assert __debug__ and mode in ("dry","test")
    out = Path(os.environ["MCEG_RESULT"])
    g = dict(np.load("work/split/train.npz"))
    registration = ROOT/registration
    audit,spec = inspect(registration,g)
    current = ticket(out.parent)
    start = json.loads((STORE/"trials"/current/"start.json").read_text())
    assert audit["trial"] in [v["trial_id"] for v in start["parents"]]
    if mode=="dry":
        assert start["settings"]["stage"]=="gate"
        b = g["b"]
        fake = b.T@np.linalg.solve(b@b.T,g["u"])
        table = Table(dict(pixel_start=g["col"],value=fake*1.e-6,analyst_mask=np.zeros(len(fake),bool)))
        np.testing.assert_allclose(parse(table,g),fake,rtol=0.,atol=1.e-7)
        for x in spec.values():
            fake[x["mask"]] = x["center"]
        result = evaluate(spec,fake)
        for gas,r in result.items():
            np.testing.assert_allclose(r["stats"],0.,atol=1.e-10)
            assert r["flags"]["controls"] and not r["flags"]["reject"]
            x = spec[gas]
            z = (x["lo"][0]-1.)*x["axes"][0]
            assert assess(x,z)["result"]=="reject"
            z += (x["hi"][3]+1.)*x["axes"][3]
            assert assess(x,z)["result"]=="invalid_controls"
        summary = "Registration verified and synthetic parsing and scoring passed. No protected access."
    else:
        assert start["settings"]["stage"]=="test"
        gates = [v["trial_id"] for v in start["parents"] if v["trial_id"]!=audit["trial"]]
        assert len(gates)==1
        gate_id = gates[0]
        gate = json.loads((STORE/"trials"/gate_id/"start.json").read_text())
        assert gate["settings"]["stage"]=="gate"
        passed = verified(ROOT/gate["settings"]["job"],"gate")
        assert passed["trial"]==gate_id
        assert audit["trial"] in [v["trial_id"] for v in gate["parents"]]
        audit.update(test=current,gate=gate_id,visit=VISIT,sha256=EXPECTED,
                     first_access_utc=datetime.now(timezone.utc).isoformat())
        record = ROOT/"first_access.json"
        with record.open("x") as f:
            f.write(json.dumps(audit,indent=2)+"\n")
            f.flush()
            os.fsync(f.fileno())
        out.with_name("access.json").write_bytes(record.read_bytes())
        path = Path.home()/"wasp107b-reserved"/"ExoSpecDB"/"production"/VISIT/"transmission_candidate.ecsv"
        assert digest(path)==EXPECTED
        y = parse(Table.read(path,format="ascii.ecsv"),g)
        result = evaluate(spec,y)
        np.save(out.with_name("released.npy"),y)
        summary = " ".join(g+" "+r["result"]+"." for g,r in result.items())+" G395H is now exploratory."
    print(summary,flush=True)
    out.with_name("scores.json").write_text(json.dumps(dict(audit=audit,mode=mode,targets=result),indent=2))
    metrics = {gas+"_"+label:dict(value=r[label],unit="probability")
               for gas,r in result.items() for label in ("p_refutation","p_support","p_line")}
    out.write_text(json.dumps(dict(summary=summary,metrics=metrics)))


if __name__=="__main__":
    run(*sys.argv[1:])
