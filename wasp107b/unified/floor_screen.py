"""Test the 80 ppm MIRI floor on the three fixed grids."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import block_diag

import admission as a
from detail import conditional, layout
from miri_scatter import scan, selected, profile, joint_check, read, U

GRIDS = ("uFloorReGrid","uFloorFine","uFloorHigh")
LAW = "noiseMIRIFlat-full"


def center(job,key):
    return job+"+uFloorCenter"+("Fixed" if job=="uFloorTransfer" else key[-3:])


def dispersion(job,label,obs,n):
    band = obs.obs["MIRI"]
    rows = obs.rows["MIRI"]
    chol = block_diag(*(o.L for o in obs.obs.values()),np.eye(2))
    d,f,_ = profile(job,label,obs)
    key,z,_,_,_ = joint_check.basis(d,f,label)
    name = job+"/"+key
    data = np.column_stack([z]*len(GRIDS))
    for i,grid in enumerate(GRIDS):
        with np.load(U/grid/"forecasts.npz") as f:
            data[:-2,i] = d.residual(f[name])
        q = read(grid+"Check","checks")["points"][name]["fixed"]["total"]
        np.testing.assert_allclose(data[:,i]@data[:,i],q,atol=1.e-6,rtol=0.)
    np.testing.assert_allclose(data[:,0],z,atol=1.e-5,rtol=0.)
    nobs = len(rows)
    scores = {"fixed":list(scan(band.L,np.zeros((nobs,0)),np.arange(nobs),
                               band.L@data[rows],band.wave,n))}
    for mode,src in (("local",job),("center",center(job,key))):
        d,f,_ = profile(src,label,obs)
        k,r,u,_,_ = joint_check.basis(d,f,label)
        assert key==k
        np.testing.assert_allclose(r,z)
        scores[mode] = list(scan(chol,chol@u,rows,chol@data,band.wave,n))
    for mode in ("fixed","local"):
        prefix = job+"/" if job=="uFloorTransfer" else ""
        prev = read(job+"Scan","scatter")[mode+"/"+prefix+label]
        np.testing.assert_allclose(scores[mode][0]["ratio"]["observed"],
                                   prev["ratio"]["observed"],atol=1.e-6,rtol=0.)
    print(name,n,flush=True)
    return name,scores


def assess(job,n):
    obs = selected("MIRIFlat-full")
    match,op = conditional()
    ix = layout()[0]["G395H"][match.mask]
    transfer = job=="uFloorTransfer"
    upper = "CO-upper-4-30~" if transfer else ""
    tags = (upper+"CS2-deep-4-300@0","CS2-deep-4-300@30")
    bank = dict(dispersion(job,LAW+tag,obs,n) for tag in tags)
    costs = {k:read(job,"scores")[k.split("/")[1]]["cost"] for k in bank}
    if transfer:
        # Fixed 520 K transfer. Verify each restart against the earlier full fit.
        prior = read("uFloorSing","scores")
        from full_pairs import SCALE, distance, square
        first = [k.split("/")[1].replace("@0_","@off_") for k in costs]
        for k,q in zip(first,costs.values(),strict=True):
            assert abs(prior[k]["cost"]-q)<.01
        with np.load(U/"uFloorSing/fits.npz") as f:
            y = f[first[0]+"_y"]-f[first[1]+"_y"]
        dp = np.subtract(*(prior[k]["p"] for k in first))
        start = distance(y,square(dp[10:12]/SCALE[10:12]),"MIRIFlat",op)
    else:
        baseline = read(job+"Powers","points")
        old, = [v for k,v in read("uMiriScreen","pairs").items() if set(k.split())==set(bank)]
        assert old["same_temperature"] and old["both"]
        start = old["fit"]
    fixed = read("uFloorDenseContrast","point")["tests"]
    local = read("uFloorDenseContrastLocal","local")["tests"]
    locations = read("uFloorDenseLocations","levels")
    for i,g in enumerate(GRIDS):
        checks = read(g+"Check","checks")
        points = checks["points"]
        a.FREE = next(k for k in points if k[:-4].endswith("-300") and "~" not in k)
        z = a.grid_check(g,costs)
        if i==0:
            allq = {j+"/"+k:v["cost"] for j in ("uMiriInside","uMiriCO","uMiriCloud")
                    for k,v in read(j,"scores").items()}
        else:
            if i==1:
                points = points | read("uFloorRimFineCheck","checks")["points"]
            allq = {k:v["fixed"]["total"] for k,v in points.items()}
        free = {k:v for k,v in allq.items() if k[:-4].endswith("-300")}
        assert len(free)==42
        uniform = {k:v for k,v in free.items() if "~" not in k}
        assert len(uniform)==14
        def optimum(m):
            seq = {int(k[-3:]):v for k,v in allq.items()
                   if k[:-4]=="uMiriInside/"+LAW+"CS2-deep-4-300@"+m}
            assert len(seq)==7
            return min(seq,key=seq.get)
        if i==0:
            np.testing.assert_allclose(list(z["q"].values()),list(costs.values()),atol=1.e-6,rtol=0.)
            if not transfer:
                np.testing.assert_allclose(z["power"],old["fit"]["power_with_constraints"])
                prev = read("uFloorGridCheck","checks")["points"]
                for k in costs:
                    np.testing.assert_allclose(z["q"][k],prev[k]["fixed"]["total"],rtol=0.,atol=1.e-6)
        pair, = [v for k,v in checks["pairs"].items() if set(k.split())==set(bank)]
        tests = pair["tests"]
        for k,h in bank.items():
            label = k.split("/")[1]
            name = g+"/"+k
            with np.load(U/g/"forecasts.npz") as data:
                resid = match.data-data[k][ix]
            means,detail = [np.linalg.norm(t@resid)**2 for t in (op.bin_operator,op.T)]
            np.testing.assert_allclose(means+detail,np.linalg.norm(match.white(resid))**2,
                                       atol=1.e-6,rtol=0.)
            if i==0 and not transfer:
                np.testing.assert_allclose([means,detail],baseline[k]["native"],atol=1.e-5,rtol=0.)
            q = sum(points[k]["fixed"]["blocks"][s]["q"] for s in ("NRS1","NRS2"))
            assert q>=means+detail-1.e-6
            lev = [locations[job+":"+g+"/"+LAW+"/"+label[len(LAW):-4]+"/"+m]
                   for m in ("fixed","local")]
            assert all(p["fit"]==label and p["positions"]==3248 for p in lev)
            tails = [fixed[name]["max_tail"]]
            tails.extend(local[x+"/"+name]["tail"] for x in (job,center(job,label)))
            yield dict(grid=g,name=k,q=z["q"][k],reference=min(uniform,key=uniform.get),
                rise=max(z["q"].values())-min(uniform.values()),t30=optimum("30"),t0=optimum("0"),
                ref_co=min(free,key=free.get),rise_co=max(z["q"].values())-min(free.values()),
                means=means,detail=detail,unmatched=q-means-detail,
                primary=z["minimum"][k],fixed64=tails[0],local64=tails[1],center64=tails[2],
                original=min(p["fixed"]["estimate"] for p in lev),
                shifted=min(p["shift_fixed"]["estimate"] for p in lev),
                search=min(p["peak"]["estimate"] for p in lev),
                extrema=min(m[i]["joint"] for m in h.values()),
                fixed_ratio=h["fixed"][i]["ratio"]["joint"],
                local_ratio=h["local"][i]["ratio"]["joint"],
                center_ratio=h["center"][i]["ratio"]["joint"],
                ratio=min(m[i]["ratio"]["joint"] for m in h.values()),
                placed=min(m[i]["placed"] for m in h.values()),
                adjacent13=min(m[i]["ratio"]["marginal"][1] for m in h.values()),
                start_power=start["power_with_constraints"],
                power=z["power"],detail_fraction=(tests["detail"]["distance"]/
                tests["columns"]["distance"])**2,sd_ratio=tests["columns"]["sd_ratio"],
                **z["repeats"])


if __name__=="__main__":
    dest = Path(os.environ["MCEG_RESULT"])
    rows = [r for job in sys.argv[2:] for r in assess(job,int(sys.argv[1]))]
    with dest.with_name("comparison.csv").open("w",newline="") as f:
        w = csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    dest.write_text(json.dumps(dict(summary="Fixed MIRI floor comparisons. Three grids. Retain the separate CO benchmark, shifted positions and 13-channel warnings.")))
