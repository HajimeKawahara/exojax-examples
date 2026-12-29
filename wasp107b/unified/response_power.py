"""Sensitivity of a fixed observing contrast to the G395H calibration."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from carbon import Sulfur
from detector import matrix
from instrument import DISPERSION, DB
from trial import digest
from family import hypothesis
from hulls import support
from marginal import TEMPS
from molecular import band
from passbands import U, arrays, layout
from repeat import view
from response import TEMPS as STARS
from robust import plan

VARIANTS = ["base","quarter","outside","plus","minus","wide","narrow","red","blue"]


def read(job,key):
    return json.loads((U/job/(key+".json")).read_text())


def pressure_profile(engine,model=""):
    if model in ("deep","upper"):
        from strata import pattern
        return pattern(engine.pressure,"CO-"+model+"-4-30")[:7]
    assert model==""
    return hypothesis(engine,"CS2+loss285",3400)[1]


def predict(job,model=""):
    dest = Path(os.environ["MCEG_RESULT"])
    engine = Sulfur()
    nu = np.asarray(engine.arts[0].nu_grid)
    f = pressure_profile(engine,model)
    ix = layout()[0]["G395H"]
    star = dict(np.load(U/"uStar/light.npz"))
    light = np.column_stack([np.interp(1.e4/nu,star["w"+str(t)],star["f"+str(t)]) for t in STARS])
    light /= light[:,[STARS.index(4400)]]
    g = arrays()[0]
    high = {}
    manifest = read(job,"manifest")
    orig = dict(np.load(U/job/"planets.npz"))
    pars = {}
    for gas,entry in manifest.items():
        if gas=="selected":
            pars[gas] = orig["points"]
            high[gas] = np.full((len(pars[gas]),len(nu)),np.nan)
            continue
        rows = np.array([read(j,"scores")[key]["p"]
                         for j,key in [s.split("/") for s in entry["names"]]])
        pars[gas] = np.tile(rows,(len(entry["values"]),1))
        pars[gas][:,entry["index"]] = np.repeat(entry["values"],len(rows))
        high[gas] = np.full((len(pars[gas]),len(nu)),np.nan)
    for t in TEMPS:
        at = [(gas,i) for gas in pars for i in np.flatnonzero(pars[gas][:,1]==t)]
        if not at:
            continue
        lines,mass = engine.traces(t,["CS2"])
        synth = band(engine,0,pars[at[0][0]][at[0][1]],lines,mass,f)
        for gas,i in at:
            high[gas][i] = synth(np.ones(8),pars[gas][i])
        print(t,len(at),flush=True)
        del lines,mass,synth
    saved = {}
    files = [Path(DISPERSION),next(DB.glob("WAVE*.fits")),next(DB.glob("lte04400*.fits"))]
    errors = dict(inputs={str(k):digest(k) for k in files})
    for key in VARIANTS:
        op = matrix(nu,g,variant=key)
        saved[key] = op@light
        for gas,y in high.items():
            # Limit the temporary contiguous copy used in CSR matrix products.
            sampled = np.vstack([(op@part.T).T for part in np.array_split(y,6)])
            assert np.isfinite(sampled).all()
            saved[key+"_"+gas] = sampled
            if key=="base":
                old = orig[gas][:,ix] if gas=="selected" else np.vstack(orig[gas][2:])[:,ix]
                errors[gas] = float(np.max(abs(old-sampled)))
                assert errors[gas]<1.e-5
        del op
        print(key,flush=True)
    with np.load(U/"uIP/stellar.npz") as data:
        np.testing.assert_array_equal(data["temp"],STARS)
        np.testing.assert_allclose(saved["base"],data["ratios"][ix],rtol=0.,atol=1.e-10)
    np.savez(dest.with_name("forecasts.npz"),**saved)
    dest.with_name("check.json").write_text(json.dumps(errors))
    dest.write_text(json.dumps(dict(summary="G395H spectra and stellar ratios for nine responses. The original response reproduces the crossed atmospheres.")))


def test(src,gas,weights):
    out = Path(os.environ["MCEG_RESULT"])
    raw = dict(np.load(U/src/"forecasts.npz"))
    tests = read(weights,"plans")
    assert tests["gas"]==gas and tests["choice"] in ("published","weak","cap")
    saved = dict(np.load(U/weights/"weights.npz"))
    rng = np.random.default_rng(814521)
    result = {}
    for mode in ("native","means"):
        tag = mode+"/Transfer-full"
        ix,v,x = view(mode,"Transfer-full")
        h = saved[tag]
        np.testing.assert_allclose(h@v.cov@h,1.,atol=1.e-7)
        np.testing.assert_allclose(h@x,0.,atol=1.e-6)
        if mode=="native":
            full = np.zeros(len(ix))
            full[v.mask] = h
            h = full
        else:
            h = v.project.T@h
        np.testing.assert_allclose(h@raw["base"],saved[tag]@v.observe(raw["base"]),atol=1.e-7)
        results = {}
        for key in VARIANTS:
            vertices = np.c_[np.ones(len(h)),1.+.05*(raw[key]-1.)]
            a,b,c = np.split(raw[key+"_"+gas],3)
            high,low = (np.vstack((a,b)),c) if gas=="CH4" else (a,b)
            neg,pos = [np.max([support(d*row,vertices,vertices)[:2] for row in bank],axis=0)
                       for d,bank in ((-h,high),(h,low))]
            upper,gap = -neg-pos
            if key=="base":
                np.testing.assert_allclose(gap,tests["tests"][tag]["lower"],atol=1.e-5,rtol=0.)
            results[key] = dict(hi=-neg[1],lo=pos[1],gap=gap,feasible=upper)
        for name,keys in (("calibration",VARIANTS[:-2]),("all",VARIANTS)):
            hi = min(results[k]["hi"] for k in keys)
            lo = max(results[k]["lo"] for k in keys)
            known = min(results[k]["gap"] for k in keys)
            results[name] = dict(hi=hi,lo=lo,gap=hi-lo,known=known,
                                 known_plan=plan(known,rng) if known>0 else None)
        for k,r in results.items():
            r["plan"] = plan(r["gap"],rng) if r["gap"]>0 else None
            print(mode,k,round(r["gap"],4),r["plan"]["n"] if r["plan"] else None,flush=True)
        result[mode] = results
    out.with_name("power.json").write_text(json.dumps(result))
    out.write_text(json.dumps(dict(summary="Fixed contrasts across responses and varying chord and disk mixtures. Check known and unknown calibration separately.")))


def repeat(src,gas,old,original,steps="24"):
    from robust import design
    out = Path(os.environ["MCEG_RESULT"])
    raw = dict(np.load(U/src/"forecasts.npz"))
    baseline,initial = read(old,"power"),read(original,"plans")["tests"]
    rng = np.random.default_rng(127865)
    result,weights = {},{}
    for name,keys in (("calibration",VARIANTS[:-2]),("all",VARIANTS)):
        rows = {}
        for tag in ("native","means"):
            ix,v,x = view(tag,"Transfer-full")
            i = v.mask if tag=="native" else slice(None)
            cases = []
            for key in keys:
                a,b,c = np.split(raw[key+"_"+gas],3)
                left,right = (np.vstack((a,b)),c) if gas=="CH4" else (a,b)
                cases.append((np.vstack((left,right)).T[i],raw[key][i]))
            r,h = design(tag,"Transfer-full",None,len(left),int(steps),rng,cases)
            ref = initial[tag+"/Transfer-full"]
            gap = baseline[tag][name]["gap"]
            assert r["lower"]<=ref["upper"]+1.e-5 and r["upper"]>=gap-1.e-5
            assert h is not None
            rows[tag] = r
            weights[name+"_"+tag] = h
            print(name,tag,r["lower"],r["upper"],r["worst"]["n"],flush=True)
        assert rows["native"]["upper"]>=rows["means"]["lower"]-1.e-5
        result[name] = rows
        out.with_name("repeats.json").write_text(json.dumps(result))
    np.savez(out.with_name("weights.npz"),**weights)
    out.write_text(json.dumps(dict(summary="Joint stellar and response sensitivity for "+gas+". Compare optimized lower and upper bounds against fixed statistics.")))


if __name__=="__main__":
    {"predict":predict,"test":test,"repeat":repeat}[sys.argv[1]](*sys.argv[2:])
