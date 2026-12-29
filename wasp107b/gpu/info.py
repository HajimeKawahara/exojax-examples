"""Compare the local information of projections of the same exposure."""
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from exojax.utils.information import orthramp, orthramp_gaussian
from exojax.utils.orthramp_windows import select_orthramp_windows

from grid import GASES, ROOT
from model import NAMES, SCALE
from observations import inputs, means, matched, Observation, total, TARGETS


def compare(obs, ref, jac, modes=None, windows=False):
    wave = obs.wave
    zeros = np.zeros(len(wave))
    ones = np.ones(len(wave))
    wh = lambda x:obs.white(obs.observe(x))
    design = wh(jac["uniform_jac"])*SCALE[:12]
    free = design[:,:10]
    gauss = design[:,10:]
    if modes is not None:
        gauss = np.column_stack([gauss,wh(modes)])
    result = {}
    for key in ("T_mbar_K",*GASES):
        k = NAMES.index(key)
        responses = [design[:,k]/SCALE[k]]
        if key in GASES:
            responses.append(wh(jac["omit_"+key]))
        ids = np.arange(10)!=k
        candidates = np.column_stack(responses)
        fit = orthramp_gaussian(zeros,free[:,ids],candidates,ones,gaussian_modes=gauss)
        q = np.array(fit["q"])
        res = dict(q=q.tolist(),sigma=float(1./np.sqrt(q[0])), eta=np.asarray(fit["eta"]).tolist())
        if windows and key in TARGETS:
            centers, scores = select_orthramp_windows(
                wave,np.array(fit["normal_responses"][:len(wave),1]),wave,
                half_width=.012,count=4,nuisance=wh(np.ones(len(ref["uniform_y"])))[:,None],
                guard=.002,max_gap=.0025)
            res["windows"] = np.c_[centers,scores].tolist()
        result[key] = res
    for gas in GASES[:5]:
        if gas+"_layer" not in jac:
            continue
        profiles = [gas+mode for mode in ("step","power","sector") if gas+mode+"_y" in ref]
        changes = (np.column_stack([ref[name+"_y"]-ref["uniform_y"] for name in profiles])
                   if profiles else np.empty((len(ref["uniform_y"]),0)))
        layer = wh(jac[gas+"_layer"])
        cases = np.column_stack([wh(changes),layer])
        full = orthramp_gaussian(zeros,free,cases,ones,gaussian_modes=gauss)
        absolute = orthramp(zeros,np.zeros((len(zeros),1)),cases,ones)
        result[gas]["profiled"] = np.sqrt(np.asarray(full["q"])).tolist()
        result[gas]["fixed"] = np.sqrt(np.asarray(absolute["q"])).tolist()
        result[gas]["profiles"] = profiles
        normal = np.asarray(full["normal_responses"])[:,len(profiles):]
        result[gas]["pressure_singular"] = np.linalg.svd(normal,compute_uv=False).tolist()
        if gas+"sector_asymmetry" in jac:
            y = wh(jac[gas+"sector_asymmetry"])
            levels = obs.white(np.column_stack([np.ones(len(wave)),obs.d]))
            res = y-levels@np.linalg.lstsq(levels,y,rcond=None)[0]
            result[gas]["asymmetry_distance"] = np.linalg.norm(res)
        # A two-zone gradient with its absolute abundance refitted.
        top = layer[:,jac["edges"][1:]<=-4.].sum(1,keepdims=True)
        q = orthramp_gaussian(zeros,free,top,ones,gaussian_modes=gauss)["q"][0]
        result[gas]["upper_q"] = float(q)
    return result


def run(training, tangents, stress=None):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dst = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    ref = dict(np.load(ROOT/training/"fits.npz"))
    jac = dict(np.load(ROOT/tangents/"jacobian.npz"))
    modes = None
    if stress:
        data = dict(np.load(ROOT/stress/"fits.npz"))
        modes = np.column_stack([.5*(data["ip_"+a+"_change"]-data["ip_"+b+"_change"])
                   for a,b in (("plus","minus"),("wide","narrow"),("hot","cool"),("red","blue"))])
    result = {}
    metrics = {}
    for variant in ("base","formal","broad","correlated"):
        c = total(g,variant)
        for frac in ((0.,.99) if variant in ("base","correlated") else (0.,)):
            tag = variant+("_strict" if frac else "")
            b,m = matched(g,frac)
            low = compare(means(g,c,b),ref,jac,modes)
            n = Observation(np.zeros(len(m)),c,g["wave"],mask=m)
            high = compare(n,ref,jac,modes,windows=tag in ("base","correlated"))
            for key in low:
                change = np.array(high[key]["q"])/np.array(low[key]["q"])
                assert np.all(change>=1.-1.e-6)
                if tag=="base" or key in TARGETS:
                    print(tag,key,"sigmas",round(low[key]["sigma"],4),round(high[key]["sigma"],4),
                          "ratio",change.round(4),flush=True)
                if key in TARGETS:
                    metrics[tag+"_"+key] = dict(value=float(change[0]),unit="information ratio")
            result[tag] = dict(means=low,native=high)
    result["all_native"] = compare(Observation(np.zeros(len(m)),total(g),g["wave"]),ref,jac,modes)
    dst.with_name("information.json").write_text(json.dumps(result,indent=2))
    dst.write_text(json.dumps(dict(summary="Paired OrthRAMP information measured. Compare realized conditional scores.",
                                  metrics=metrics)))


if __name__=="__main__":
    run(*sys.argv[1:])
