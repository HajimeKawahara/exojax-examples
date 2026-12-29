"""Pressure broadening stress test at nine fitted WASP-107 b atmospheres."""
import json
import os
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np

from carbon import BANDS, RARE, Sulfur
from detail import conditional, layout, U
from errors import selected
from opacity import GASES, run
from orthogonal import clean
from planet import manifest, matrix
from solve import contamination
from strata import pattern

MAJOR = GASES[:5]
PROFILES = ("CO-deep-4-30","CO-upper-4-30","CS2-deep-4-30","CS2-upper-4-30")


def build(width):
    out = Path(os.environ["MCEG_RESULT"])
    for band in BANDS:
        for source,ext,gases in [("","Main",MAJOR),("uTrace","",("CS2",)),("uRareCS","Minor",RARE)]:
            sub = out.parent/(band+ext)
            sub.mkdir()
            os.environ["MCEG_RESULT"] = str(sub/"result.json")
            run(band,"510",trace=source,species=",".join(gases),width=width)
    out.write_text(json.dumps(dict(summary="Standard ExoJAX tables at 510 K after scaling the pressure widths by "+width+".")))


def planets(engine):
    for job,labels in [("uWeakRetry",("off","ppb30")),("uScaleRefits",("CS2+loss285+limited",)),
                       ("uLevelProfiles",PROFILES),("uCSKnee",("CS2-deep-4-300","CS2-deep-2-300"))]:
        rows = json.loads((U/job/"scores.json").read_text())
        with np.load(U/job/"fits.npz") as f:
            for label in labels:
                k = "noiseThree-full"+label+"_510"
                p = np.array(rows[k]["p"])
                profile = pattern(engine.pressure,label if label.startswith(("CO-","CS2-")) else "base")
                yield label,p,f[k+"_y"],jnp.asarray(profile),contamination(p,3400)


def change(tables,src,gas):
    if gas=="CS2":
        return tables
    j = MAJOR.index(gas)
    return tuple(xs[:j]+(matrix(src+"/"+b+"Main",gas,510),)+xs[j+1:]
                 for b,xs in zip(BANDS,tables,strict=True))


def refit(src,gases):
    from low_ch4 import model
    from solve import Results, fit_case
    from strata import Layered

    scale = manifest(src+"/midMain","grid")["width"]
    label = src.removeprefix("uWidths")
    out = Results()
    engine = Sulfur()
    tables = engine.load(510)
    fits = list(planets(engine))
    shifts = dict(np.load(U/"uWidthsCheck/shifts.npz"))
    for gas in gases.split(","):
        grids = change(tables,src,gas)
        for key,p,y,_,_ in fits:
            if key.startswith(("CO-","CS2-")):
                hyp = Layered(star=3400,label=key,trace="CS2",constraint="limited",
                              methane=np.log10(3.e-8))
                profile = None
            else:
                name = "free" if "+" in key else key
                hyp,profile = model(engine,name)
            expected = y+shifts[f"{scale:g}/{gas}/{key}"]
            actual = hyp.forward(engine,grids,510,profile)(p)
            np.testing.assert_allclose(actual,expected,rtol=0.,atol=1.e-5)
            views = ["full"]
            if gas=="CO" and not key.startswith("CS2-"):
                views += ["native","means","sing"]
            alt = p.copy()
            alt[3:10] = [-2.,-3.5,-2.,-5.8,-4.,-5.,-5.]
            alt[15:20],alt[22] = .01,-4.2
            for view in views:
                obs = selected("Three-"+view)
                tag = f"noiseThree-{view}{gas}{label}~{key}_510"
                fit,spread = fit_case(tag,engine,grids,510,obs,hyp,[p,alt],profile)
                assert fit.status>0 and fit.optimality<20
                if hyp.methane or hyp.remove:
                    assert abs(p[6]-fit.p[6])<1.e-10
                out.add(tag,obs,fit,spread)
        del grids
    out.save("Three refits at 510 K. Perturb one molecular width at a time and keep the detector operator fixed.")

def test(*sources):
    out = Path(os.environ["MCEG_RESULT"])
    engine = Sulfur()
    states = list(planets(engine))
    full = selected("Three-full")
    obs,op = conditional()
    ix = layout()[0]["G395H"][obs.mask]
    w = clean(obs,op)[1][:8]
    tables = engine.load(510)
    lines,mass = engine.traces(510,["CS2"])
    weights = np.zeros_like(states[0][2])
    with np.load(U/"uLevelRepeat/weights.npz") as f:
        for k,sign in (("F444W",1.),("MIRI",-1.)):
            h,v = f[k],full.obs[k]
            np.testing.assert_allclose(f[k+"_wave"],v.wave)
            weights[full.ix[k][v.mask]] = sign*h/np.sqrt(2.*(h@v.cov@h))
    records,values = {},{}
    for src in sources:
        scale, = {manifest(src+"/"+b+x,"grid")["width"] for b in BANDS for x in ("","Main","Minor")}
        trace = Sulfur(grid=src)
        alt,other = trace.traces(510,["CS2"])
        np.testing.assert_array_equal(mass,other)
        for gas in (*MAJOR,"CS2"):
            grids = change(tables,src,gas)
            for key,p,y,profile,color in states:
                tag = f"{scale:g}/{gas}/{key}"
                extra = alt if gas=="CS2" else lines,10.**p[22]*profile[7:],mass
                z = np.asarray(engine.model(p[:15],profile[:7],grids,extra))*color
                if scale==1. or (gas=="CH4" and key=="off"):
                    np.testing.assert_allclose(z,y,atol=1.e-5,rtol=0.)
                delta = z-y
                v = delta[ix]
                means,detail = [np.linalg.norm(t@v) for t in (op.bin_operator,op.T)]
                np.testing.assert_allclose(np.hypot(means,detail),np.linalg.norm(obs.white(v)),atol=1.e-8)
                dz = -w@v
                assert max(abs(dz))<=detail+1.e-7
                r = op.T@(obs.data-y[ix])
                dq = full.residual(z)**2-full.residual(y)**2
                parts = {k:dq[i].sum() for k,i in full.rows.items()}
                np.testing.assert_allclose(sum(parts.values()),dq.sum(),atol=1.e-8)
                records[tag] = dict(dq=dq.sum(),parts=parts,peak=max(abs(full.observe(delta))),
                    norm=np.linalg.norm(full.white(full.observe(delta))),means=means,detail=detail,
                    detail_q=np.sum((r-op.T@v)**2-r**2),lines=dz.tolist(),pair=weights@delta)
                values[tag] = delta
            print(src,gas,len(records),flush=True)
    out.with_name("widths.json").write_text(json.dumps(records,allow_nan=False))
    np.savez(out.with_name("shifts.npz"),**values)
    out.write_text(json.dumps(dict(summary="Fixed-planet costs, G395H detail and F444W minus MIRI under common pressure width changes.")))


if __name__=="__main__":
    if sys.argv[1]=="build":
        build(sys.argv[2])
    elif sys.argv[1]=="fit":
        refit(*sys.argv[2:])
    else:
        test(*sys.argv[1:])
