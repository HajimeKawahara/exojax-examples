"""Gate one read per visit. The filename index contains no sampled values."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np

from forecast import read, ROOT
from provenance import verified, ticket
from transport import calibrate, measure
from trial import STORE
from visit_io import parse
from visits import select
from wings import row, LEFT, RIGHT

WORK = Path.home()/"wasp107b-reserved/exojax-examples/wasp107b/work"
CAM = ("F322W2","F444W","MIRI")
INDEX = "a4d79d0824260c0f89ba555ac6269a4150159dfd114a104b786ada05f7cb316f"
ARCHIVE = "0394975d1104140842459122caa6b30293379edccab0feaac8a41674399165e2"
ORDER1 = "c0698d28a65276f3011c7b676bd7295d6fb31b75f8ab0ffe81e1d0d89401c209"


def check(band):
    reg,gate = ROOT/("reg"+band),ROOT/("gate"+band)
    a,b = verified(reg,"preregister"),verified(gate,"gate")
    evidence = json.loads((gate/"gate.json").read_text())
    assert evidence["trial"]==a["trial"] and evidence["band"]==band
    assert evidence["positive"]=="reject" and evidence["negative"]=="invalid"
    rule = json.loads((reg/"rules.json").read_text())
    assert rule["band"]==band
    return dict(registration=a,gate=b),rule,read(reg.name+"/predictions.npz")


def log(out,name,record):
    record.update(trial=ticket(out.parent),first_access_utc=datetime.now(timezone.utc).isoformat())
    with (ROOT/(name+"_access.json")).open("x") as f:
        f.write(json.dumps(record,indent=2)+"\n")
        f.flush()
        os.fsync(f.fileno())
    out.with_name("access.json").write_text(json.dumps(record,indent=2))


def evaluate(raw,spec,table):
    edges,y,err,meta = parse(raw,spec["band"])
    a,b = select(table,spec["pair"],edges)
    result = measure(edges.mean(0),err,y,a,b,spec["degree"])
    result.update(metadata=meta,sha256=hashlib.sha256(raw).hexdigest(),pair=spec["pair"],
                  calibration=calibrate(result,spec["seed"]+100))
    if "spots" in table:
        from activity import stress
        from transport import critical
        axis = critical(edges.mean(0),err,a,b,spec["degree"])[0][:,0]
        np.testing.assert_allclose(axis@y,result["stats"][0])
        test = stress(table,edges,spec["pair"],axis,result)
        assert test["limit"]>=result["limit"][0]-1.e-6
        result.update(sensitivity=test)
        if result["result"]=="reject" and not test["pass_veto"]:
            result["result"] = "unstable"
    if spec["band"]=="F444W":
        from transport import kernels
        w = row(edges,np.ones(len(y),bool))
        fraction = np.maximum(0.,np.minimum(edges[1],RIGHT)-np.maximum(edges[0],LEFT))/(edges[1]-edges[0])
        result["wings"] = dict(data=w@y,preferred=(w@a).tolist(),challenge=(w@b).tolist(),
            extra_ppm=191.19053640692204*(w@fraction),
            errors={k:np.sqrt(w@v@w) for k,v in kernels(err).items()})
    return result,dict(edges=edges,depth=y,error=err)


def run(mode):
    out = Path(os.environ["MCEG_RESULT"])
    current = ticket(out.parent)
    start = json.loads((STORE/"trials"/current/"start.json").read_text())
    parents = [p["trial_id"] for p in start["parents"]]
    assert __debug__ and mode in ("SOSS","index","archive")
    assert start["settings"]["stage"]==("metadata" if mode=="index" else "test")
    jobs = {band:check(band) for band in (("SOSS",) if mode=="SOSS" else CAM)}
    assert all(a["gate"]["trial"] in parents for a,_,_ in jobs.values())
    record = dict(mode=mode,verified={k:v[0] for k,v in jobs.items()})
    if mode=="index":
        log(out,mode,record)
        data = (WORK/"sealed/index.json").read_bytes()
        assert hashlib.sha256(data).hexdigest()==INDEX
        manifest = json.loads(data)["FinalResults.zip"]
        assert manifest["sha256"]==ARCHIVE
        out.with_name("members.json").write_text(json.dumps(manifest["members"],indent=2))
        out.write_text(json.dumps(dict(summary="Filename index verified. Freeze reduced table choices before reading any member.")))
        return
    if mode=="archive":
        seal = verified(ROOT/"tableChoice","selection")
        assert seal["trial"] in parents
        chosen = json.loads((ROOT/"tableChoice/members.json").read_text())
        index = json.loads((ROOT/"visitIndex/members.json").read_text())
        assert set(chosen)==set(jobs)
        record.update(selection=seal,members=chosen)
        log(out,mode,record)
        members = {path for sources in chosen.values() for path in sources.values()}
        with zipfile.ZipFile(WORK/"sealed/FinalResults.zip") as archive:
            assert {x.filename:x.file_size for x in archive.infolist()}==index
            data = {path:archive.read(path) for path in members}
    else:
        log(out,mode,record)
        raw = (WORK/"soss/W107b_exoTEDRF_NIRISS_SOSS_O1.txt").read_bytes()
        assert hashlib.sha256(raw).hexdigest()==ORDER1
        data = {"O1":raw}
        chosen = {"SOSS":{"primary":"O1"}}
    reports,values,metrics = {},{},{}
    for band,(_,spec,table) in jobs.items():
        reports[band] = rows = {}
        for label,path in chosen[band].items():
            key = band+"_"+label
            values[key+"_source"] = np.frombuffer(data[path],dtype=np.uint8)
            try:
                rows[label],d = evaluate(data[path],spec,table)
                values.update({key+"_"+k:v for k,v in d.items()})
                metrics[key] = dict(value=rows[label]["p"][0],unit="probability")
            except Exception as exc:
                rows[label] = dict(result="invalid",error=repr(exc))
            print(band,label,rows[label]["result"],rows[label].get("p",rows[label].get("error")),flush=True)
    np.savez(out.with_name("released.npz"),**values)
    out.with_name("scores.json").write_text(json.dumps(reports,indent=2))
    summary = ". ".join(k+" "+v.get("primary",{}).get("result","unavailable") for k,v in reports.items())
    out.write_text(json.dumps(dict(summary=summary+". Visits spent. Check sensitivity before any inference.",metrics=metrics)))


if __name__=="__main__":
    run(sys.argv[1])
