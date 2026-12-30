"""Audit aggregate tables without reading the spectrum or reopening a prediction."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[1]/"mceg/evidence"


def rows(name):
    with (EVIDENCE/f"{name}39.csv").open() as stream:
        return list(csv.DictReader(stream))


def indexed(name):
    data = rows(name)
    result = {(r["gas"],r["case"]):r for r in data}
    assert len(data)==len(result)
    return result


def stable(row):
    return (float(row["min_ess"])>=200 and float(row["peak"])<=.05 and
            float(row["replicate_span"])<=max(.5,.1*abs(float(row["update"]))))


def sensitivity():
    alt = rows("alternate")
    temps = rows("temperature")
    assert len(alt)==len({(a["product"],a["gas"]) for a in alt})==26
    assert all(stable(a) for a in alt)
    assert len(temps)==len({(a["step_K"],a["case"]) for a in temps})==9
    assert all(stable(a) for a in temps)
    grids = rows("grids")
    assert len(grids)==len({(a["grid"],a["gas"],a["case"]) for a in grids})==60
    for a in grids:
        assert abs(float(a["shift_lnK_N"])-float(a["shift_lnK_B"])-float(a["shift_update"]))<1.e-8
    for a in alt+temps+rows("alternateChecks"):
        assert str(stable(a))==a["stable"]
        assert abs(float(a["lnK_N"])-float(a["lnK_B"])-float(a["update"]))<1.e-8
    cross = {r["step_K"]:r for r in rows("thermalSupport")}
    narrow = {r["step_K"]:float(r["update"]) for r in temps if r["case"]=="G"}
    assert set(cross)=={"18.75","37.5","75.0"}
    diff = []
    for a in temps:
        b = cross[a["step_K"]]
        assert a["gas"]==b["gas"]=="CO2" and 0.<float(b["tail_GS"])<1.
        assert float(b["tail_ess"])>=200 and float(b["tail_peak"])<=.05
        assert stable(dict(b,update=b[a["case"]],replicate_span=b["span_"+a["case"]]))
        assert abs(float(a["update"])-narrow[a["step_K"]]-float(a["interaction"]))<1.e-8
        diff.append(abs(float(a["update"])-float(b[a["case"]])))
    for a in rows("thermalMarginals"):
        assert float(a["q16"])<=float(a["q50"])<=float(a["q84"])
    modes = rows("thermalModes")
    assert len(modes)==len({(a["step_K"],a["case"],a["sampling"]) for a in modes})==12
    for a in modes:
        assert all(0.<=float(a[k])<=1. for k in ("direct1","direct2","pair1","pair2","pooled"))
        assert float(a["high_ess"])>=1.
    print("Largest direct vs balanced difference on temperature grids",max(diff))


def check():
    pin = json.loads((EVIDENCE/"registration39.json").read_text())
    event = json.loads((EVIDENCE/"event39.json").read_text())
    assert pin["action"]=="score_once" and pin["alpha"]==.002
    assert pin["locked_files"]["power.csv"]==hashlib.sha256((EVIDENCE/"power39.csv").read_bytes()).hexdigest()
    assert datetime.fromisoformat(pin["time_utc"])<datetime.fromisoformat(event["time"])
    assert all(pin[key]==event[key] for key in ("observation","forecast"))
    for key,file in (("protocol","protocol.md"),("scorer","score.py"),("gate","release.py")):
        assert pin[key]==hashlib.sha256(Path(__file__).with_name(file).read_bytes()).hexdigest()

    scores,errors,revised = map(indexed,("scores","precision","verification"))
    assert set(scores)==set(errors)=={(g,c) for g in pin["models"][1:] for c in pin["cases"]}
    flags,passed = [],[]
    for (gas,case),r in scores.items():
        if not stable(r | errors[gas,case]):
            flags.append((gas,case))
        decision = (float(r["null_tail"])<pin["alpha"] and float(r["update"])>0
                    and min(float(r["p_minus8"]),float(r["p_plus8"]))>=.001)
        assert str(decision)==r["passes"]
        if case=="GS" and decision:
            passed.append(gas)
    assert set(flags)<=set(revised)
    for key,r in revised.items():
        assert stable(r) and r["locked_update"]==scores[key]["update"]
    for group in (scores,revised):
        for (gas,case),a in group.items():
            d = float(a["lnK_N"])-float(a["lnK_B"])
            assert abs(d-float(a["update"]))<1.e-8
            assert abs(d-float(group[gas,"G"]["update"])-float(a["interaction"]))<1.e-8
    for name in ("abundance","followupAbundance","alternateAbundance"):
        for a in rows(name):
            for scale in ("B","N"):
                assert float(a[scale+"16"])<=float(a[scale+"50"])<=float(a[scale+"84"])
            assert abs(float(a["N50"])-float(a["B50"])-float(a["shift"]))<1.e-10

    for probe in ("signal_mean","signal95"):
        low = {(a["gas"],a["case"]) for a in rows("tailSupport")
               if a["probe"]==probe and float(a["tail_ess"])<200}
        assert low==set(flags)

    sweep = rows("resolution")
    assert len(sweep)==len({(r["gas"],r["R"],r["phase"]) for r in sweep})==240
    for r in sweep:
        assert stable(r) and r["stable"]=="True"
        if r["R"]=="10000":
            assert int(r["bins"])==3328 and abs(float(r["update"]))<1.e-8
        if r["R"]=="300" and float(r["phase"])==0:
            primary = (scores | revised)[r["gas"],"GS"]
            assert abs(float(r["update"])-float(primary["update"]))<1.e-8
    sensitivity()
    print("Primary projections passing the registered rule",passed)
    print("Initial numerical flags",flags)
    print("Largest split vs balanced difference",
          max(abs(float(r["split_update"])-float(r["update"])) for r in revised.values()))
    print("Verified odds, interactions and binning limits")


if __name__=="__main__":
    check()
