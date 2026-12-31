"""Reweight the same posterior integrals under prespecified perturbations."""
import sys
import time
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

from atmosphere import F_INDEX, illuminate, GASES
from likelihood import measure, likelihood, ARMS
from posterior import spectra, quantile, weights
from replay import stats
from trial import WORK, OUT, save, read, digest

CASES = ("nominal", "R100", "R600", "phase", "diagonal", "long", "double", "linear",
         "masked", "shift+", "shift-", "LSF+", "LSF-", "S_core", "M_long", "M_raw")


def relevant(b, name):
    if name.startswith("M_"):
        return b == "M"
    if name == "S_core":
        return b == "S"
    if name.startswith(("R","phase","shift","LSF")):
        return b == "G"
    return True


def configuration(b, name):
    d = measure(b, name if name in ("long","double","diagonal") else
                "raw" if name == "M_raw" else "design", name if name in ("linear","masked") else "y")
    i = np.arange(len(d["y"]))
    if name in ("S_core","M_long"):
        select = ((d["wave"] >= 1.) & (d["wave"] <= 2.4)) if b == "S" else (d["wave"] >= 7.)
        i = i[select]
        d = {k:v[np.ix_(i,i)] if k=="covariance" else v[i] for k,v in d.items()}
    r = int(name[1:]) if name in ("R100","R600") else 300
    fn, args = likelihood(b,d,r,.5 if name == "phase" else 0.)
    return jnp.asarray(i), fn, args


def evaluate(b, p, raw, ratios, name):
    idx, fn, args = configuration(b, name)
    def one(par, planet, colors, args):
        mu = illuminate(planet,colors,par[9],par[F_INDEX[b]])
        if name.startswith(("shift","LSF")):
            sign = 1. if name.endswith("+") else -1.
            mu = mu.at[0].add(sign*mu[1 if name.startswith("shift") else 2])
        return fn(mu[:,idx],args)
    runner = jax.jit(jax.vmap(one, in_axes=(0,0,None,None)))
    result = []
    for k in range(0,len(p),512):
        sl = slice(k,k+512)
        result.append(np.asarray(runner(jnp.asarray(p[sl]),jnp.asarray(raw[sl],dtype=float),ratios,args)))
    return np.concatenate(result)


def assess(job):
    begin = time.monotonic()
    root = WORK / job
    source = read(root/"replay.json")
    if digest(root / "mass.npz") != source["files"]["mass.npz"]:
        raise ValueError("Changed inputs")
    with np.load(root/"mass.npz") as f:
        p, base, full = f["p"], f["base"], f["logl"]
    likelihoods = []
    for b in "GSM":
        raw = spectra(root,b)
        with np.load(WORK / f"opt{b}1/optics.npz") as f:
            colors = jnp.asarray(f["ratios"])
        result = {}
        for case in CASES:
            if not relevant(b, case):
                result[case] = result["nominal"]
                continue
            result[case] = evaluate(b,p,raw,colors,case)
            print(b, case, round(time.monotonic()-begin,1))
        likelihoods.append(result)
    output = {}
    for name in CASES:
        g,s,m = [ll[name] for ll in likelihoods]
        values = np.column_stack((g, g+s, g+s+m))
        if name == "nominal":
            np.testing.assert_allclose(values, full, rtol=0., atol=1.e-5)
        cases = {}
        for model in sorted({row["model"] for row in source["slots"].values()}):
            groups = [np.arange(v["start"],v["end"]) for v in source["slots"].values() if v["model"] == model]
            if len(groups) < 2:
                raise ValueError("Missing replicate")
            idx = np.concatenate(groups)
            mass = base[:,None]+values
            summary = stats(mass[idx]-np.log(len(groups)))
            summary["z_runs"] = [logsumexp(mass[i], axis=0).tolist() for i in groups]
            if model == "all":
                w = np.exp(weights(mass[idx]))
                summary["median"] = [[float(quantile(x,y)[1]) for x in p[idx].T] for y in w.T]
            cases[model] = summary
        output[name] = cases
    save(OUT/"sensitivity.json", dict(source=job, arms=ARMS, tests=output))


def compare(main, omissions):
    full, omitted = [read(WORK / job / "sensitivity.json")["tests"] for job in (main,omissions)]
    result = {}
    for name in CASES:
        table = {}
        for gas in GASES[:5]:
            f, o = full[name]["all"], omitted[name][gas]
            logbf = np.array(f["z"])-o["z"]
            eff = np.minimum(f["ess"],o["ess"])
            peak = np.maximum(f["peak"],o["peak"])
            delta = logbf[1::2]-logbf[::2]
            est = np.array(f["z_runs"])-o["z_runs"]
            d = est[:,1::2]-est[:,::2]
            spread = np.ptp(d,axis=0)
            ok = (eff>=500.) & (peak<=.05)
            table[gas] = dict(logbf=logbf.tolist(), delta=delta.tolist(), spread=spread.tolist(),
                 ess=eff.tolist(), peak=peak.tolist(), usable=((ok[::2]&ok[1::2])&(spread<=.5)).tolist())
        result[name] = table
        print(name, np.round([table[g]["delta"][1] for g in GASES[:5]],2),
              [table[g]["usable"][1] for g in GASES[:5]])
    save(OUT / "controls.json", dict(arms=ARMS, tests=result))


if __name__ == "__main__":
    if len(sys.argv) == 2:
        assess(sys.argv[1])
    else:
        compare(*sys.argv[1:])
