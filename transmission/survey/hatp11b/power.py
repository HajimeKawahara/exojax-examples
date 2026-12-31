"""Calibrate and verify predictive improvement with four normalized refits per pair."""
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp
from scipy.stats import beta

from atmosphere import START
from injections import NULLS, STRENGTHS, fixtures
from likelihood import measure
from predict import density, geometry, prepare_z
from trial import WORK, OUT, read, save, digest

ARMS = ("B", "N", "BS", "NS")


def observations(folder):
    manifest = read(folder / "pairs.json")
    n, ledger = manifest["count"], manifest["ledger"]
    design = dict(G=measure("G"), S=measure("S"))
    arrays = {k:np.empty((n, len(design[b]["y"]))) for k,b in zip("gsv","GSG")}
    for row in ledger:
        path = folder / row["file"]
        if digest(path) != row["sha256"]:
            raise ValueError("Changed synthetic observation")
        with np.load(path) as f:
            for k, arr in arrays.items():
                arr[row["start"]:row["end"]] = f[k]
    return design, arrays, ledger


def setup(design, arrays):
    maps = []
    for b, kind, k, r in (("G","B","g",300), ("G","N","g",300),
                          ("S","B","s",150), ("G","H","v",300)):
        proj = geometry(design[b], kind, resolution=r)
        z = prepare_z(proj, arrays[k])
        for part in proj:
            part.source = jnp.asarray(part.source)
            part.matrix = jnp.asarray(part.matrix)
        maps.append((proj, z))
    return maps


@jax.jit
def reduce_mass(logw, marks):
    peak = jnp.max(logw, axis=1)
    mass = jnp.exp(logw-peak[:,None])
    total = mass.sum(1)
    square = jnp.square(mass).sum(1)
    mean = (mass @ marks)/total[:,None]
    return jnp.column_stack((peak+jnp.log(total), 2.*peak+jnp.log(square), peak, mean))


def accumulate(old, new):
    if old is None:
        return new
    a, b, c = (old[...,i] for i in range(3))
    u, v, w = (new[...,i] for i in range(3))
    norm = np.logaddexp(a, u)
    mean = (old[...,3:]*np.exp(a-norm)[...,None]+new[...,3:]*np.exp(u-norm)[...,None])
    return np.concatenate((np.stack([norm,np.logaddexp(b,v),np.maximum(c,w)], axis=-1), mean), axis=-1)


def evaluate(maps, p, base, planets, colors, fresh, batch=512):
    begin = time.monotonic()
    totals = None
    nodes, weights = np.polynomial.legendre.leggauss(6)
    for i in range(0, len(p), batch):
        sl = slice(i, i+batch)
        par = jnp.asarray(p[sl])
        g, s = [jnp.asarray(planet[sl], dtype=float) for planet in planets]
        data = [(g,par[:,10],colors[0]), (g,par[:,10],colors[0]), (s,par[:,11],colors[1])]
        ll = []
        for (proj,z), (model,f,ratios) in zip(maps[:3],data,strict=True):
            ll.append(sum(density(proj,z,model,par[:,9],f,ratios)))
        b, n, aux = ll
        def score(f):
            return sum(density(*maps[3],g,par[:,9],f,colors[0]))
        if fresh is None:
            validation = None
            for node, weight in zip(nodes, weights, strict=True):
                term = score(jnp.full(len(par),.1*(1.+node)))+np.log(weight*.5)
                validation = term if validation is None else jnp.logaddexp(validation,term)
        else:
            validation = score(jnp.asarray(fresh[sl]))
        # Posterior CDF at the specified reference truth and mean abundance.
        gas = par[:,3:8]
        marks = jnp.column_stack([gas, (gas <= jnp.asarray(START[3:8])).astype(jnp.float64)])
        mass = []
        for l in (b, n, b+aux, n+aux):
            raw = l+jnp.asarray(base[sl])
            mass.append([reduce_mass(raw, marks), reduce_mass(raw+validation, marks)])
        new = np.asarray(jnp.stack([jnp.stack(x) for x in mass]))
        totals = accumulate(totals, new)
        if i % (batch*50) == 0:
            print(i, len(p), round(time.monotonic()-begin, 1))
    return totals


def run(support, pairs, method="mc"):
    if method not in ("mc","gl6"):
        raise ValueError("Unknown coverage integration rule")
    design, arrays, ledger = observations(WORK / pairs)
    mats = setup(design, arrays)
    del arrays
    root = WORK / support
    info = read(root / "support.json")
    for file, pin in info["files"].items():
        if digest(root/file) != pin:
            raise ValueError("Changed proposal support")
    spectra = [np.load(root / (b+".npy"), mmap_mode="r") for b in "GS"]
    colors = [jnp.asarray(fixtures(b)["colors"]) for b in "GS"]
    with np.load(root / "prior.npz") as prior:
        p, base = prior["p"], prior["base"]
    rng = np.random.default_rng(info["seed"]+1300000)
    f = rng.uniform(0., .2, len(p)) if method=="mc" else None
    stats = evaluate(mats, p, base, spectra, colors, f)
    if not np.isfinite(stats).all():
        raise ArithmeticError("Unstable weights")
    path = OUT / "statistics.npy"
    np.save(path, stats)
    save(OUT / "result.json", dict(support=support, source=info, sha256=digest(path),
         pairs=pairs, pairs_sha256=digest(WORK / pairs / "pairs.json"), ledger=ledger,
         arms=ARMS, simulations=stats.shape[2], seed=info["seed"], method=method))


def contrast(stats):
    score = stats[:,1,:,0]-stats[:,0,:,0]
    return (score[1::2]-score[::2]).T


def rates(x):
    k, n = int(x.sum()), len(x)
    lo = beta.ppf(.05,k,n-k+1) if k else 0.
    hi = beta.ppf(.95,k+1,n-k) if k < n else 1.
    return dict(k=k, n=n, rate=k/n, lower95=float(lo), upper95=float(hi))


def combine(*jobs):
    if len(jobs) < 2:
        raise ValueError("At least two independent integrations")
    total, independent, seeds = None, [], []
    for name in jobs:
        root = WORK / name
        meta = read(root / "result.json")
        if digest(root / "statistics.npy") != meta["sha256"] or meta["seed"] in seeds:
            raise ValueError("Changed or repeated integration")
        if total is not None and (meta["pairs_sha256"] != pairs or meta.get("method","mc") != method):
            raise ValueError("Cannot compare different trials")
        pairs = meta["pairs_sha256"]
        method = meta.get("method","mc")
        seeds.append(meta["seed"])
        raw = np.load(root / "statistics.npy")
        independent.append(contrast(raw))
        total = accumulate(total, raw)
    deltas = contrast(total)
    spread = np.ptp(independent, axis=0)
    ess = np.exp(2.*total[...,0]-total[...,1])
    peak = np.exp(total[...,2]-total[...,0])
    sl = {(row["phase"], row["case"]):slice(row["start"],row["end"]) for row in meta["ledger"]}
    cutoffs = {k:float(np.quantile(deltas[sl["calibration", k],1],.975,method="higher")) for k in NULLS}
    cutoff = max(0., *cutoffs.values())
    summary = {}
    for key, select in sl.items():
        name = key[0]+"-"+key[1]
        change = deltas[select]
        primary = change[:,1]
        keep = ess[2:,0,select].min(0)
        target = ess[2:,1,select].min(0)
        pmax = peak[2:,:,select].max(axis=(0,1))
        support = (keep >= 500) & (target >= 100) & (pmax <= .05)
        error = spread[select,1]
        summary[name] = dict(**rates(primary>cutoff),
            q=np.quantile(change,[.05,.5,.95],axis=0).tolist(),
            raw_positive=float(np.mean(primary>0.)), abs_change95=float(np.quantile(error,.95)),
            ess05=float(np.quantile(keep,.05)), predictive_ess05=float(np.quantile(target,.05)),
            peak95=float(np.quantile(pmax,.95)), supported=float(np.mean(support)),
            abundance_mean=total[3,0,select,3:8].mean(0).tolist(),
            cdf90=np.mean((total[3,0,select,8:13]>.05)&(total[3,0,select,8:13]<.95), axis=0).tolist())
    tests = [summary["verification-"+k] for k in NULLS]
    point = summary["verification-minimum"]
    verify = np.concatenate([spread[sl["verification", k],1] for k in (*NULLS,*STRENGTHS)])
    p95 = float(np.quantile(verify,.95))
    valid = dict(false_alarms=bool(max(r["upper95"] for r in tests) <= .05),
                 power=bool(point["lower95"] >= .80), replication=bool(p95 <= .5))
    # A weakly supported trial is counted adversely as an additional diagnostic.
    adverse = {}
    for scenario in (*NULLS, "minimum"):
        s = sl["verification",scenario]
        ok = ((ess[2:,0,s].min(0)>=500) & (ess[2:,1,s].min(0)>=100) &
              (peak[2:,:,s].max(axis=(0,1))<=.05))
        yes = deltas[s,1]>cutoff
        adverse[scenario] = rates(yes & ok if scenario=="minimum" else yes | ~ok)
    valid["support"] = (adverse["minimum"]["lower95"] >= .8 and
                        all(adverse[k]["upper95"] <= .05 for k in NULLS))
    output = dict(seeds=seeds, method=method, trials=len(deltas), cutoffs=cutoffs, threshold=cutoff,
                  spread95=p95, tests=valid, passed=all(valid.values()), rows=summary, adverse=adverse)
    print("threshold", cutoff, "spread", p95, valid)
    for key, row in summary.items():
        print(key, row["k"], row["n"], round(row["rate"],4), np.round(row["q"][1],3),
              round(row["abs_change95"],3), round(row["supported"],3))
    np.savez(OUT / "scores.npz", delta=deltas, integrations=np.asarray(independent), ess=ess, peak=peak)
    save(OUT / "power.json", output)


if __name__ == "__main__":
    if sys.argv[1] == "combine":
        combine(*sys.argv[2:])
    elif sys.argv[1] == "run":
        run(*sys.argv[2:])
    else:
        raise ValueError("Choose run or combine")
