"""Compare the added abundance screen to the fixed and selected residual tests."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

import admission as a


SHALLOW = "CS2-deep-4-30"
DEEP = "CS2-deep-4-300"
STOCK = "free-frontCS~"
MAIN = STOCK+DEEP
LAW = "noiseThree-full"
CASES = [
    ("uCSMethane",510,tag,0,30) for tag in (SHALLOW,DEEP)
]+[
    ("uCSStock",510,tag,0,30) for tag in ("free-frontCS",STOCK+SHALLOW)
]+[
    ("uCSStock",545,MAIN,0,30),
    ("uCSTight",545,MAIN,10,40),
    ("uCSTight",545,MAIN,30,60)
]


def checks(grid):
    corrected = grid in {"uFirmGrid", "uTieGrid", "uCSFine"}
    return a.read(grid+("Distances" if corrected else "Check"),"checks")


def evaluate(job,t,tag,lo,hi,step):
    group = "uCS" if t==510 else "uFirm"
    grid = group+step
    warm = "uFirm"+step
    standard = checks(warm)["points"]["uCSStock/"+LAW+MAIN+"_545"]
    a.FREE = ("uCSMethane/"+LAW+DEEP+"_510" if t==510 else "uCSStock/"+LAW+MAIN+"_545")
    with (a.U/(job+"All")/"candidates.csv").open() as f:
        rows = {r["key"]:r for r in csv.DictReader(f)}
    keys = [job+"/"+LAW+tag+"@"+str(k)+"_"+str(t) for k in (lo,hi)]
    assert hi-lo==30
    if not all(k in rows for k in keys):
        raise ValueError("Temperature differs from recorded minimum")
    costs = {k:float(rows[k]["q"]) for k in keys}
    point = checks(grid)
    pair, = [v for k,v in point["pairs"].items() if set(k.split())==set(keys)]
    tests = pair["tests"]
    power = norm.cdf(np.hypot(tests["full"]["distance"],np.sqrt(pair["scale"]))-norm.isf(.01))
    np.testing.assert_allclose(power,pair["power_with_constraints"],atol=1.e-8)
    q = {k:point["points"][k]["fixed"]["total"] for k in keys}
    repeats = {s:tests[s]["visits"] for s in ("full","columns","bin_only")}
    if step=="Grid":
        np.testing.assert_allclose(list(q.values()),list(costs.values()),rtol=0.,atol=1.e-6)
        minimum = min(float(rows[k]["tail"]) for k in keys)
    else:
        minimum = min(a.grid_check(grid,costs)["minimum"].values())

    label = group+"Dense"
    fixed = a.read(label+"Contrast","point")["tests"]
    local = a.read(label+"ContrastLocal","local")["tests"]
    positions = a.read((grid if step=="Grid" else label)+"Locations","levels")
    tails,orig,shift,scan = [],[],[],[]
    for k in keys:
        spectrum = k if step=="Grid" else grid+"/"+k
        tails.append(fixed[spectrum]["max_tail"])
        for u in (job,job+"+"+group+"Center"):
            tails.append(local[u+"/"+spectrum]["tail"])
        for mode in ("fixed","local"):
            r = positions[job+":"+grid+"/"+LAW+"/"+k.split(LAW)[1][:-4]+"/"+mode]
            assert r["fit"]==k.split("/")[1] and r["positions"]==3248
            orig.append(r["fixed"]["estimate"])
            shift.append(r["shift_fixed"]["estimate"])
            scan.append(r["peak"]["estimate"])
    raw = max(q.values())-standard["fixed"]["total"]
    return dict(source=job,profile=tag,temperature=t,low_ppb=lo,high_ppb=hi,grid=step,
        low_q=q[keys[0]],high_q=q[keys[1]],
        rise_over_545=raw,base_eligible=all(rows[k]["eligible"]=="True" for k in keys),
        grid_minimum=minimum,line_64=min(tails),original=min(orig),shifted=min(shift),
        location_search=min(scan),power=power,detail_fraction=(tests["detail"]["distance"]/
        tests["columns"]["distance"])**2,**repeats)


def mixed(step,ratios=False):
    base = "uRatioSet" if ratios else "uMixedCO"
    grid = base+step
    evidence = checks(grid)
    fixed = a.read(base+"DenseContrast","point")["tests"]
    local = a.read(base+"DenseContrastLocal","local")["tests"]
    positions = a.read(base+"DenseLocations","levels")
    fits = a.read("uRatioRestart" if ratios else "uCloudStarts","scores")
    points = evidence["points"]
    if ratios:
        pairs = {}
        for key in ("both2","CO16"):
            for job in ("uRatioControl","uRatioRestart"):
                x = [k for k in points if k.startswith(job+"/") and "+"+key+"@" in k]
                assert len(x)==2 and all(k.endswith("_510") for k in x)
                pairs[" ".join(x)] = None if job=="uRatioRestart" else False
    else:
        free = [k for k in points if k.endswith(("300_520","300_530"))]
        assert len(free)==4
        a.FREE = min(free,key=lambda k:points[k]["fixed"]["total"])
        pairs = a.read("uMethaneProfiles","pairs")
        original, = [k for k in pairs if k.endswith("_520")]
        pairs[" ".join("uCloudStarts/"+k.split("/")[1] for k in original.split())] = None
    for pair,ref in pairs.items():
        members = pair.split()
        t, = set(k[-3:] for k in members)
        if ratios:
            key, = set(k.split("+")[1].split("@")[0] for k in members)
            a.FREE, = [k for k in points if k.endswith("+"+key+"_530")]
        costs = {}
        line,orig,shift,scan,starts = [],[],[],[],[]
        for k in members:
            job,label = k.split("/")
            costs[k] = a.read(job,"scores")[label]["cost"]
            starts.append(costs[k]-fits[label]["cost"])
            spec = grid+"/"+k
            line.append(fixed[spec]["max_tail"])
            for ext in ("","+uRatioCenter" if ratios else "+uMixedCenter"+t):
                line.append(local[job+ext+"/"+spec]["tail"])
            for mode in ("fixed","local"):
                p = positions[job+":"+grid+"/"+LAW+"/"+label[len(LAW):-4]+"/"+mode]
                assert p["fit"]==label and p["positions"]==3248
                orig.append(p["fixed"]["estimate"])
                shift.append(p["shift_fixed"]["estimate"])
                scan.append(p["peak"]["estimate"])
        z = a.grid_check(grid,costs,"uMixedCOGridRanksRetry" if grid=="uMixedCOGrid" else None)
        if step=="Grid":
            np.testing.assert_allclose(list(z["q"].values()),list(costs.values()),atol=1.e-6,rtol=0.)
            if ref:
                assert abs(z["power"]-ref["fitted"]["power_with_constraints"])<1.e-7
        match, = [v for k,v in evidence["pairs"].items() if set(k.split())==set(members)]
        tests = match["tests"]
        yield dict(temperature=t,grid=step,cloud_restart=ref is None,
            reference=a.FREE,rise=z["rise"],
            max_start_change=max(map(abs,starts)),primary=min(z["minimum"].values()),
            line_64=min(line),original=min(orig),shifted=min(shift),search=min(scan),
            power=z["power"],detail_fraction=(tests["detail"]["distance"]/
            tests["columns"]["distance"])**2,columns_real=tests["columns"]["sd_ratio"]**-2,
            **z["repeats"])


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    steps = ("Grid","Fine","High")
    if sys.argv[1:]==["ratios"]:
        rows = [r for step in steps for r in mixed(step,True)]
        message = "Repeat the 510 K methane contrasts at both isotope settings. Use the corresponding 530 K references."
    elif sys.argv[1:]==["mixed"]:
        rows = [r for step in steps for r in mixed(step)]
        message = "Check both methane comparisons with different CO profiles on three grids. Retain the tests at the shifted bands."
    else:
        rows = [evaluate(*case,step) for case in CASES for step in steps]
        message = "Compare seven specified .03 ppm starting contrasts on three grids. Retain the shifted position warning separately from the location search."
    with out.with_name("comparison.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out.write_text(json.dumps(dict(summary=message)))
