"""Recover the low-methane point forecasts and set numerical proposal offsets."""
import json
import os
from pathlib import Path

import numpy as np

from instrument_posterior import BANDS, measured, read, U
from marginal import Atmosphere, FIFTH, direct, free, likelihood, prior
from solve import contamination


def run():
    dest = Path(os.environ["MCEG_RESULT"])
    model = Atmosphere(limit=1)
    archive = read("uCameras384","visits")
    fits = []
    errors = {}
    for k,(lo,hi) in BANDS.items():
        job = "uLeave"+k
        with np.load(U/job/"fits.npz") as a:
            for label,r in read(job,"scores").items():
                if "ppb30_" not in label:
                    continue
                tag = "weakBare" if "plain+" in label else "weak"
                p = np.array(r["p"])
                assert p[6]==np.log10(3.e-8) and (p[22]==-30.)==(tag=="weakBare")
                target = archive[k][job+"/"+label]
                assert set(r["free"])==set(free(tag))-{1}|set(range(15,20))-{17 if k=="F444W"else 19}
                quiet = a[label+"_y"]/contamination(p,3400)
                fits.append((p,quiet,tag,k,target))
    assert len(fits)==20
    fits.sort(key=lambda x:x[0][1])
    physical = np.stack([np.asarray(model(p)) for p,*_ in fits])
    y0 = np.stack([x[1] for x in fits])
    errors["ppm"] = np.max(abs(y0-physical))
    high = measured(y0,384,False)
    err = []
    for i,(_,_,_,k,t) in enumerate(fits):
        block = "Three/"+k+"/"
        value = high[block+"whole"][i]
        err.extend([value-t["logp"],value-high[block+"rest"][i]-t["windows"][str(BANDS[k][0])]])
    errors["point"] = np.max(np.abs(err))
    rng = np.random.default_rng(45870)
    values = []
    for tag,src in (("weak","uCommonGasARef"),("weakBare","uCommonCS2ARef")):
        a = np.array([prior(u,tag)for u in rng.random((70,len(free(tag))))])
        assert (a[:,6]==np.log10(3.e-8)).all()
        assert ((a[:,22]==-30.)==(tag=="weakBare")).all()
        assert np.all(a[:,15:20]==0.)
        ref = read(src,"reference")
        with np.load(U/src/"draws.npz") as data:
            ix = np.concatenate([np.argsort(data["ll"][:,ref["labels"].index("Edge-"+m)])[-10:]
                                 for m in ("native","means","sing")])
            sample = np.vstack(([z for _,z,t,*_ in fits if t==tag],data["y"][ix]))
            values.append(sample)
    y = np.vstack(values)
    columns = measured(y,96)
    target = np.stack([columns[k] for k in FIFTH],axis=1)
    for use in (True,False):
        op = likelihood(96,svd=use,instrument=True)
        errors["svd" if use else "dense"] = np.max(abs(np.stack([op(z) for z in y])-target))
    original = likelihood(96)
    errors["old"] = max(np.max(abs(np.asarray(original(z))-direct(z,96))) for z in y[::10])
    controls = ["Three-full","Three-dropF444W","Three-dropMIRI"]
    exact = np.stack([direct(z,96,controls) for z in y])
    errors["direct"] = abs(exact-target[:,:3]).max()
    assert max(errors.values())<1.e-6,errors
    refs = {}
    for tag,a in zip(("weak","weakBare"),np.split(target,2)):
        peak = a.max(0)
        peak[:3] -= 1.5
        refs[tag] = peak.tolist()
        print(tag,np.round(peak,2),flush=True)
    print(errors,flush=True)
    dest.with_name("quadrature.json").write_text(json.dumps(dict(
        labels=FIFTH,references=refs,errors=errors),allow_nan=False))
    dest.write_text(json.dumps(dict(summary="Recovered 20 point forecasts and checked the three likelihoods per G395H view. Offsets are only for exploration.")))


if __name__=="__main__":
    run()
