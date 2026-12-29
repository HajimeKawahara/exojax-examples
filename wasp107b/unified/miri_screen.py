"""Compare the MIRI variance refits at their best temperatures and at 510 K."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from admission import read, U
from detail import conditional
from full_pairs import distance, square, SCALE
from temperature_screen import review


def check(job,repeats):
    scatter = read("uMiriNoiseRatios" if job=="uMiriNoise" else job+"Scan","scatter")
    for repeat in repeats:
        for name,v in read(repeat,"scatter").items():
            mode,src,label = name.split("/")
            assert src==job
            k = mode+"/"+label
            np.testing.assert_allclose(v["ratio"]["observed"],scatter[k]["ratio"]["observed"],
                                       atol=1.e-7,rtol=0.)
            scatter[k] = v
    points = read(job+"Powers","points")
    norms = read(job+"Norm","scores")
    baseline = {k.split("/")[-1]:v for j in ("uWeakRetryNorm","uScaleNorm","uCSMethaneNorm")
                for k,v in read(j,"scores").items() if "/noiseThree-full/" in k}
    baseline["free"] = baseline["CS2+loss285+limited"]
    costs = read(job,"scores")
    for r in review(job):
        k = r["label"]
        name = k[:-4]
        obs = points[job+"/"+k]
        assert obs["best"] and obs["cost"]==r["q"]
        rule = obs["law"]
        x = costs[k]
        mean,detail = obs["native"]
        total = sum(obs["fixed"]["blocks"][b]["q"] for b in ("NRS1","NRS2"))
        np.testing.assert_allclose(total,x["chi"]["G395H"],atol=1.e-6,rtol=0.)
        # The 528 means use 3007 of the 3020 detector columns.
        assert total>=mean+detail-1.e-6
        v = norms["/".join((job,job+"Check","noise"+rule+"-full",obs["tag"]))]
        cal = v["calibration"]["MIRI"]
        assert v["channels"]==3365 and len(cal["amplitudes_sd"])==4
        ref = baseline[obs["tag"]]
        r.update(law=rule,normalized=v["normalized"],blocks=v["block_total"],
                 delta_norm=v["normalized"]-ref["normalized"],
                 delta_blocks=v["block_total"]-ref["block_total"],
                 delta_miri_blocks=v["block_logp"]["MIRI"]-ref["block_logp"]["MIRI"],
                 miri_star=x["p"][19],miri_peak=cal["peak"],miri_chi=x["chi"]["MIRI"],
                 means=mean,detail=detail,unmatched=total-mean-detail)
        for mode in ("fixed","local"):
            a = scatter[mode+"/"+name]
            if mode=="local":
                assert a["fit"]==k
            r[mode+"_extrema"] = a["joint"]
            r[mode+"_ratio"] = a["ratio"]["joint"]
            r[mode+"_placed"] = a["placed"]
        yield r


def run(*items):
    out = Path(os.environ["MCEG_RESULT"])
    _,op = conditional()
    best,rows,pairs = {},[],{}
    for item in items:
        job,*repeats = item.split(":")
        cases = list(check(job,repeats))
        fits = read(job,"scores")
        old = read(job+"All","pairs")
        with np.load(U/job/"fits.npz") as d:
            for law,profile in sorted({(r["law"],r["profile"]) for r in cases}):
                group = {r["methane_ppb"]:r for r in cases if (r["law"],r["profile"])==(law,profile)}
                assert sorted(group)==["0","30","free"]
                q = group["free"]["q"]
                key = (law,profile)
                best[key] = min(q,best.get(key,q))
                a,b = [group[s]["label"] for s in ("0","30")]
                delta = np.subtract(fits[a]["p"][10:12],fits[b]["p"][10:12])
                result = distance(d[a+"_y"]-d[b+"_y"],square(delta/SCALE[10:12]),law,op)
                name = " ".join(job+"/"+k for k in (a,b))
                power = result["power_with_constraints"]
                same = a[-3:]==b[-3:]
                for k,v in old.items():
                    if set(k.split())==set(name.split()):
                        assert same and abs(power-v["fit"]["power_with_constraints"])<1.e-8
                pairs[name] = dict(same_temperature=same,fit=result)
                for r in group.values():
                    r.update(same_temperature=same,power=power)
        rows.extend(cases)

    wide = {(r["law"],r["profile"]):r["q"] for r in rows
            if r["job"]=="uMiriNoise" and r["methane_ppb"]=="free"}
    co = read("uMiriCO","scores")
    lines = read("uMiriCOLines","tests")["tests"]
    for tag in {k[:-4] for k in co}:
        k = min((k for k in co if k[:-4]==tag),key=lambda k:co[k]["cost"])
        assert co[k]["optimality"]<5. and co[k]["status"]>0
        p = lines["uMiriCO/"+k]
        print(k,co[k]["cost"],p["joint"],p["maximum"],flush=True)
    reference = min(v["cost"] for v in co.values())
    checks = ("primary","fixed64","local64","levels","search","fixed_extrema",
              "local_extrema","fixed_ratio","local_ratio")
    for r in rows:
        law = r["law"]
        r["wide_within"] = r["q"]-wide[law,r["profile"]]
        r["wide_all"] = r["q"]-min(q for (l,p),q in wide.items() if l==law)
        r["rise_within"] = r["q"]-best[law,r["profile"]]
        r["rise_all"] = r["q"]-min(q for (l,p),q in best.items() if l==law)
        r["rise_co"] = max(r["q"]-reference,r["rise_all"]) if law=="MIRIFlat" else None
        r["minimum"] = min(r[k] for k in checks)
        r["smallest"] = min(checks,key=r.get)
        good = r["eligible"] and r["minimum"]>.05
        r["wide_pass"] = good and r["wide_all"]<=3.
        r["inside"] = good and r["rise_all"]<=3.
        r["co_pass"] = good and r["rise_co"]<=3. if law=="MIRIFlat" else None
    index = {r["job"]+"/"+r["label"]:r for r in rows}
    for k,pair in pairs.items():
        pair["both"] = all(index[m]["inside"] for m in k.split())
        pair["wide"] = all(index[m]["wide_pass"] for m in k.split())
        if index[k.split()[0]]["law"]=="MIRIFlat":
            pair["co"] = all(index[m]["co_pass"] for m in k.split())
    with out.with_name("comparison.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out.with_name("pairs.json").write_text(json.dumps(pairs,allow_nan=False))
    out.write_text(json.dumps(dict(summary=f"{len(rows)} MIRI refits. Compare each to both free references under that law. Retain shifted locations and the 13-channel dispersion test separately. Check grid stability before interpreting power.")))


if __name__=="__main__":
    run(*sys.argv[1:])
