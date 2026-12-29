"""Use the released G395H covariance to test shared noise in each block."""
import csv
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import norm

from detail import U, conditional, digest, layout

assert digest(U/"depot/methods/spectral_separation/separation.py")=="1436f20cdf6f20e666d08029064a921545b94edf7952940cca05926464f085a1"
assert digest(U/"depot/methods/repeat_design/allocation.py")=="d127bf856b9c3764d4bdb28f701954c3076488b9beec3213e82d15cdec08ec0f"
from methods.repeat_design.allocation import choose


def challenge(ix, cases, bank, out):
    """Measure transfer before selecting a different test on the extended set."""
    source = U/"uFloorRepeats"
    models = {}
    for job in ("uMiriInside","uMiriCloud"):
        for t in (500,510,520,530,540,545,550):
            second = "uFloorRimFine" if t in (500,545,550) else (
                "uFloorFine" if job=="uMiriInside" else "uCloudReturn")
            for label,ref in (("base",job),("fine",second),("high","uFloorHigh")):
                base = label=="base"
                prefix = ("" if base else job+"/")+"noiseMIRIFlat-fullCS2-deep-4-300@"
                with np.load(U/ref/("fits.npz" if base else "forecasts.npz")) as f:
                    models[f"{job}_{label}_{t}"] = tuple(
                        f[prefix+k+"_"+str(t)+("_y" if base else "")][ix] for k in ("30","0"))
    assert len(models)==42
    models.update({k+"_"+j:v for (k,j),v in bank.items()})
    a,b = [np.column_stack(s) for s in zip(*models.values())]
    rows = []
    with np.load(source/"weights.npz") as saved, (source/"plans.csv").open() as f:
        np.testing.assert_array_equal(ix,saved["channel_index"])
        for r in csv.DictReader(f):
            if not r["visits"]:
                continue
            w,level = saved[r["weight_key"]],float(r["threshold"])
            x,y = [np.column_stack(s) for s in zip(*cases[r["case"]])]
            assert norm.cdf((w@y).max()-level)<=.01000001
            np.testing.assert_allclose(norm.cdf((w@x).min()-level),float(r["power"]),atol=1e-9)
            power,size = norm.cdf(w@a-level),norm.cdf(w@b-level)
            keys = list(models)
            rows.append(dict(key=r["weight_key"],power=power.min(),size=size.max(),
                 low=keys[power.argmin()],off=keys[size.argmax()],
                 passed=power.min()>=.8-1e-8 and size.max()<=.01+1e-8))
    with out.with_name("transfer.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return list(models.values())


def run(extended=False):
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    ix = layout()[0]["G395H"][obs.mask]
    levels = (op.bin_operator,op.T)
    z = norm.isf(.01)
    need = z+norm.ppf(.8)
    designs = ((0,0),(.01,.01),(.05,.05),(.05,0),(0,.05),(0,None),(.01,None),(.05,None))
    grids = ("uFloorReGrid","uFloorFine","uFloorHigh")
    bank,limits = {},{}
    with (U/"uFloorScreen/comparison.csv").open() as f:
        records = list(csv.DictReader(f))
    for grid in grids:
        tests = json.loads((U/(grid+"Check")/"checks.json").read_text())["pairs"]
        with np.load(U/grid/"forecasts.npz") as f:
            for job in ("uMiriInside","uFloorTransfer","uMiriPivot"):
                keys = [r["name"] for r in records if r["grid"]==grid and r["name"].startswith(job+"/")]
                low,off = sorted(keys,reverse=True,key=lambda k:"@30_" in k)
                assert "@30_" in low and "@0_" in off
                pair, = [v for k,v in tests.items() if set(k.split())==set(keys)]
                a,b = f[low][ix],f[off][ix]
                for matrix,label in zip(levels,("bin_only","detail")):
                    np.testing.assert_allclose(np.linalg.norm(matrix@(a-b)),pair["tests"][label]["distance"],atol=1e-9)
                bank[grid,job] = (a,b)
                if job=="uMiriInside":
                    d2 = sum(pair["d2"].values())
                    limits[grid] = dict(critical=d2/(need**2-pair["scale"]),
                        power_all=norm.cdf(np.sqrt(d2/.05+pair["scale"])-z))
    cases = {g:[bank[g,"uMiriInside"]] for g in grids}
    cases["both_CO"] = [v for (_,j),v in bank.items() if j!="uMiriPivot"]
    cases["include_510"] = list(bank.values())
    if extended:
        cases = {"extended":challenge(ix,cases,bank,out)}
    costs = np.arange(1,2001)
    rows,weights = [],{}
    for name,models in cases.items():
        a,b = [np.column_stack(s) for s in zip(*models)]
        blocks = [(m@a,m@b) for m in levels]
        d2 = np.stack([np.sum((x[:,:,None]-y[:,None,:])**2,axis=0).ravel() for x,y in blocks])
        for rm,rd in designs:
            eff = np.stack([costs/(1+(costs-1)*r) if r is not None else np.zeros_like(costs)
                            for r in (rm,rd)],axis=1)
            bound = np.sqrt((eff@d2).min(1))
            feasible = costs[bound>=need]
            r = choose(blocks,eff,costs,need)
            row = dict(case=name,means=rm,detail=rd,status=r.status,
                       pair_min=int(feasible[0]) if len(feasible) else None,
                       visits=None,power=None,threshold=None,weight_key=None,limit=None)
            if rm and rd!=0:
                q = np.array([1/rm,1/rd if rd else 0])@d2
                row["limit"] = norm.cdf(np.sqrt(q.min())-z)
            if r.index is not None:
                n = int(costs[r.index])
                w = sum(np.sqrt(e)*(m.T@h) for e,m,h in zip(eff[r.index],levels,r.weights))
                mu,nu = w@a,w@b
                np.testing.assert_allclose(mu.min()-nu.max(),r.gap,atol=1e-8,rtol=0.)
                var = sum(h@h/(e if e else 1.) for h,e in
                          zip((m@(obs.cov@w) for m in levels),eff[r.index]))
                np.testing.assert_allclose(var,1.,atol=1e-8,rtol=0.)
                assert n>=row["pair_min"] and r.gap>=need
                key = f"w{len(rows)}"
                row.update(visits=n,power=norm.cdf(r.gap-z),threshold=nu.max()+z,weight_key=key)
                weights[key] = w
            if name in grids and rm==0 and rd in (0,None):
                archived, = {int(v["columns" if rd==0 else "bin_only"]) for v in records
                             if v["grid"]==name and v["name"].startswith("uMiriInside/")}
                assert r.status=="optimal" and archived==row["visits"]==row["pair_min"]
            rows.append(row)
    with out.with_name("plans.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez(out.with_name("weights.npz"),**weights,channel_index=ix)
    out.with_name("limits.json").write_text(json.dumps(limits,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Shared variance in G395H means and conditional detail. Finite fixed atmospheres, one-sided size .01 and power .8.")))


if __name__=="__main__":
    import sys
    assert sys.argv[1:] in ([],["extended"])
    run(bool(sys.argv[1:]))
