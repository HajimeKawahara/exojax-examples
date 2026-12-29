"""Check the recorded evidence for a conditional decision on spent observations."""
import csv
import json
from math import ceil, hypot, isclose
import os
from pathlib import Path
import sys

from scipy.stats import norm
from mceg.trial import verify

from admission import FAMILIES, FREE, U, read, reference
from status import counts, history, roots, trials


def assessment():
    result = {}
    for name,check in read("uAdmission","screen").items():
        assert check["passes_grid_screen"]
        q,pair = reference(FAMILIES[name][0])
        fit = pair["fit"]
        tests = fit["tests"]
        d = tests["full"]["distance"]
        power = norm.cdf(hypot(d,fit["scale"]**.5)-norm.isf(.01))
        assert isclose(power,fit["power_with_constraints"]) and power<.8
        assert pair["rise"]<=3. and isclose(pair["rise"],check["grids"]["uDenseGrid"]["rise"])
        n = {}
        for key in ("full","columns","bin_only"):
            x = tests[key]
            n[key] = ceil(((norm.isf(.01)+norm.ppf(.8))/x["distance"])**2)
            assert n[key]==x["visits"]
        assert isclose(tests["columns"]["distance"]**2,
                       tests["bin_only"]["distance"]**2+tests["detail"]["distance"]**2)
        result[name] = dict(q=q,power_including_scales=power,visits=n,
            grid_power=[x["power"] for x in check["grids"].values()],
            start_power=check["start_power"])
    assert set(result)==set(FAMILIES)
    centered = read("uTangent","tails")
    tails = []
    for law in ("Three","Equal"):
        for key,v in read("uTangent"+law,"combined").items():
            job,label,_ = key.split("/")
            src = job.split("+")[0]
            r = centered[src+"/"+label]
            assert abs(r["5e-05"]["tail"]-v["line_tail"])<1.e-7
            c = read("uTangent"+src[1:],"checks")[label]
            tails.extend([v["p"],v["line_tail"],c["tail"],c["native_scan"]["bonferroni"]])
            tails.extend(12.*a["smaller_tail"]["estimate"] for a in c["blocks"].values())
            tails.extend(a["tail"]["lo"] for a in c["regions"].values())
            tails.extend(v["marginal"][s] for s in ("lines","peak","both","sum"))
    assert min(tails)>.05
    weak = read("uScaleLines","tests")["tests"][FREE]
    quoted = read("uWideCheck","checks")["pFullCS2+loss285+limited"]["tail"]
    assert quoted<.05 and weak["joint"]<.05 and weak["maximum"]<.05
    return dict(pairs=result,smallest_centered_tail=min(tails),
                reported_external_errors=quoted,free_methane_line_tail=weak["joint"])


def agreement(table):
    evidence = {}
    with (U/table/"comparisons.csv").open() as f:
        for r in csv.DictReader(f):
            model = r["model"]
            if model=="self":
                continue
            count = min(len(r[k].split()) for k in ("full","omission"))
            stable = count>=2 and float(r["pair_range"])<.5
            assert (r["stable"]=="True")==stable
            if r["view"] in ("Edge-native","Edge-means","Edge-sing","Mix-native"):
                base = r["relative_to"]
                if base in ("","Edge-means","Mix-means"):
                    name = r["view"]+(" vs "+base if base else "")
                    evidence.setdefault(model,{})[name] = float(r["pooled"]) if stable else None
    return evidence


def expanded():
    estimates = {}
    for gas,job in (("CH4","uCoveredMethane"),("CO","uCoveredCO"),("CS2","uCoveredSulfur")):
        views = {}
        with (U/job/"comparison.csv").open() as f:
            for r in csv.DictReader(f):
                if r["sample"]!="all":
                    continue
                n,m = (len(r[k].split()) for k in ("full","omission"))
                lo,hi = float(r["low"]),float(r["high"])
                assert isclose(hi-lo,float(r["pair_range"]))
                supported = min(n,m)>=2 and hi-lo<.5
                assert supported==(r["stable"]=="True")
                key = r["view"]+(" vs "+r["relative_to"] if r["relative_to"] else "")
                views[key] = dict(pairs=n*m,limits=[lo,hi],
                                  stable_log_factor=float(r["pooled"]) if supported else None)
        assert len(views)==6
        estimates[gas] = views
    return estimates


def stronger_reference():
    """Keep the second sensitivity screen separate from the initial rule."""
    groups = {}
    with (U/"uInventoryScreen/comparison.csv").open() as f:
        for r in csv.DictReader(f):
            k = (r["source"],r["profile"],r["low_ppb"],r["high_ppb"])
            groups.setdefault(k,[]).append(r)
    assert len(groups)==7
    def passes(r):
        return (r["base_eligible"]=="True" and float(r["rise_over_545"])<=3.
                and min(float(r[k]) for k in ("grid_minimum","line_64","original","location_search"))>.05)
    for rows in groups.values():
        assert [r["grid"] for r in rows]==["Grid","Fine","High"]
    eligible = [k for k,v in groups.items() if all(map(passes,v))]
    assert eligible==[("uCSMethane","CS2-deep-4-300","0","30")]
    rows = groups[eligible[0]]
    q = [float(r["rise_over_545"]) for r in rows]
    assert 3.-q[-1]<abs(q[-1]-q[-2])
    assert all(float(r["shifted"])<.05 and float(r["power"])<.05 for r in rows)
    return dict(profile=eligible[0][1],temperature=510,methane_ppb=[0,30],
        rise_over_free_545=q,margin_resolved=False,shifted_positions_fail_if_fixed=True,
        power_at_size_01=[float(r["power"]) for r in rows],
        columns=int(rows[-1]["columns"]),means=int(rows[-1]["bin_only"]))


def floor():
    with (U/"uFloorScreen/comparison.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==18
    result = []
    for g in ("uFloorReGrid","uFloorFine","uFloorHigh"):
        pairs = read(g+"Check","checks")["pairs"]
        for j in ("uMiriInside","uFloorTransfer","uMiriPivot"):
            ab = {r["name"]:r for r in rows if r["grid"]==g and r["name"].startswith(j+"/")}
            v, = [p for k,p in pairs.items() if set(k.split())==ab.keys()]
            p = norm.cdf((sum(v["d2"].values())+v["scale"])**.5-norm.isf(.01))
            assert len(ab)==2 and all(isclose(float(r["power"]),p) for r in ab.values())
            for k in ("full","columns","bin_only"):
                assert all(int(r[k])==ceil(v["tests"][k]["sd_ratio"]**-2) for r in ab.values())
            result.append(dict(grid=g,pair=j,power=p))
    return result


def run(table,statement=None):
    out = Path(os.environ["MCEG_RESULT"])
    report = assessment()
    report["initial_stable_log_odds"] = agreement(table)
    if table=="uTableAll":
        report["expanded_edge"] = expanded()
        report["sensitivity_at_original_temperatures"] = stronger_reference()
    if statement:
        report["miri_floor"] = floor()
        review = json.loads(Path(statement).read_text())
        assert not report.keys()&review.keys() and "earlier_trials" not in review
        assert review["outcome"] in ("conditional_identification_limit","incomplete")
        assert review["new_visits"]==[] and report["expanded_edge"]
        assert counts["open"]==1 and not counts["check"]
        for _,job,key,_,state,_ in history:
            if job==out.parent.name:
                continue
            v = verify(key,store=trials.parent,work=roots[key])
            assert not v["parent_issues"] and v["finish"]["input_check"]=="matched",job
            if state=="completed":
                assert v["status"]=="PASS",job
            else:
                assert state in ("interrupted","failed"),job
        report.update(review,earlier_trials={k:n for k,n in counts.items() if k!="open"})
    out.with_name("decision.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    out.write_text(json.dumps(dict(summary=report.get("summary","Numerical consistency check only. No new decision."))))


if __name__=="__main__":
    run(*sys.argv[1:])
