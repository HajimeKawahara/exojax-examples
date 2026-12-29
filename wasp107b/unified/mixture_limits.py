"""Can stellar mixtures produce two independent overlap observables at once?"""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2

from passbands import U,layout,Sample
from overlap import compare
from trial import digest

METHOD = U/"depot/methods/stellar_mixture"
assert digest(METHOD/"mixture.py")=="7c95360845c60701d9cee249ab148e8c6f55e4e55c73d5e3d91c753a7a9d0473"
sys.path.insert(0,str(METHOD))
from mixture import support


def check(obs,model,star,F):
    limits = {}
    for k in ["F322W2","F444W"]:
        slopes,levels = {},{}
        test = compare(obs,k,"G395H",{"raw":np.zeros_like(model)},weights=slopes,levels=levels)
        stats = test["raw"]
        # Level and slope errors are orthogonal. Keep the second coordinate
        # in ppm and normalize both for a simultaneous ellipse.
        y = np.array([stats["slope_ppm_um"],stats["level"]])
        scale = np.array([stats["slope_sd"],test["sd"]])
        templates = []
        for band,(ix,h) in slopes.items():
            x = np.stack([h,levels[band]])*model[ix]
            nz = np.any(x!=0.,axis=0)
            template = 1.+F*(star[ix[nz]]-1.)
            templates.append((x[:,nz],template))
        gaps,ceiling = [],[]
        angle = np.arange(360)*np.pi/180.
        directions = np.column_stack((np.cos(angle),np.sin(angle)))/scale
        for w in directions:
            top = 0.
            for x,s in templates:
                top += support(w@x,s,s).upper
            ceiling.append(top)
            gaps.append(w@y-top)
        gaps = np.array(gaps)
        i = np.argmax(gaps)
        dual = abs(directions[:,1])
        # Only report a necessary level allowance. Compatibility is not
        # sufficient for a common stellar map or a fit to the spectra.
        floor = gaps-np.sqrt(chi2.ppf(.95,2))
        impossible = np.any((dual < 1.e-10)&(floor>0.))
        value = np.max(floor[dual>=1.e-10]/dual[dual>=1.e-10])
        limits[k] = dict(observed=y.tolist(),sigma=scale.tolist(),direction=directions[i].tolist(),
                  joint_distance_lower=max(0.,float(gaps[i])),
                  distance_with_offset={c:max(0.,float(np.max(gaps-c*dual))) for c in (100,200,500)},
                  minimum_calibration_95_ppm=None if impossible else max(float(value),0.),
                  fails_slope=bool(impossible),ceiling=ceiling[i])
    return limits


def main(job="",family=""):
    out = Path(os.environ["MCEG_RESULT"])
    with np.load(U/"uIP/stellar.npz") as tab:
        stars = tab["ratios"]
    model = np.full(len(layout()[1]),20500.)
    if job:
        with np.load(U/job/"fits.npz") as f:
            key = str(f[family+"_best"])
            assert not f[key+"_p"][15:20].any()
            model = f[key+"_y"]
    result = {}
    for mode in ("all","sing"):
        obs = Sample(mode=mode,omit={"F322W2":[(0.,2.90),(3.70,6.)],"F444W":[(4.97,6.)]})
        result[mode] = {}
        for f in [.03,.05,.10,.20]:
            r = check(obs,model,stars,f)
            result[mode][f] = r
            print(mode,f,[(k,round(v["joint_distance_lower"],2),v["minimum_calibration_95_ppm"])
                         for k,v in r.items()],flush=True)
    out.with_name("mixtures.json").write_text(json.dumps(result,indent=1))
    out.write_text(json.dumps(dict(summary="Conservative stellar slope and level feasibility bounds over eight PHOENIX vertices. Fixed planet and conditional noise, exploratory.")))


if __name__=="__main__":
    main(*sys.argv[1:])
