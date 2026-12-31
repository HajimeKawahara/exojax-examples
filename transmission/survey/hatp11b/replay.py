"""Independent posterior integration on every incident frequency at each instrument."""
import gc
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import brentq

from atmosphere import load_band, illuminate, F_INDEX
from likelihood import ARMS, likelihood, measure
from trial import WORK, OUT, digest, save, read


def stats(mass):
    z = logsumexp(mass, axis=0)
    w = np.exp(mass-z)
    return dict(z=z.tolist(), ess=(1./np.sum(w*w, axis=0)).tolist(), peak=w.max(axis=0).tolist())


def select(job, model, cap):
    root = WORK / job
    info = read(root / "samples.json")[model]
    path = root / (model+".npz")
    if digest(path) != info["sha256"]:
        raise ValueError("Changed proposal")
    with np.load(path) as f:
        p, base, guide = f["p"], f["log_base"], f["guide"]
    # Independent probability sampling with a known inclusion correction.
    weight = logsumexp(guide+base[:, None]-np.array(info["z"]), axis=1)
    if len(weight) > cap:
        mass = .65*(weight-weight.max())
        shift = brentq(lambda s: np.exp(np.minimum(0., s+mass)).sum()-cap, -50., 1.-mass.min())
        log_inc = np.minimum(0., shift+mass)
    else:
        log_inc = np.zeros(len(weight))
    rng = np.random.default_rng(info["seed"]+1000000)
    keep = np.log(rng.uniform(size=len(weight))) < log_inc
    bb = (base-log_inc)[keep]
    chosen = guide[keep]
    z = logsumexp(chosen+bb[:, None], axis=0)
    print(job, model, "kept", len(bb), "guide logZ change", (z-np.array(info["z"])).round(4))
    return p[keep], bb, chosen


def map_batch(fn, p, args, batch):
    for j in range(0, len(p), batch):
        block = p[j:j+batch]
        v = np.pad(block, ((0, batch-len(block)), (0,0)), mode="edge")
        yield j, np.asarray(fn(jnp.asarray(v), args))[:len(block)]


def evaluate(b, p, dest, batch=4, job=None, bins=None):
    """Memory-bounded full calculations sorted into overlapping temperature ranges."""
    begin = time.monotonic()
    if job is None:
        job = f"opt{b}1"
    info = read(WORK / job / "response.json")
    n = info["shape"][1]
    if dest is None:
        result = np.empty((len(p), 3, n), dtype="<f4")
    else:
        result = np.lib.format.open_memmap(dest, mode="w+", dtype="<f4", shape=(len(p), 3, n))
    t = np.array(read(WORK / info["lines"] / "lines/grid.json")["temps"])
    if np.any((p[:, 1] < t[0]) | (p[:,1] > t[-1])):
        raise ValueError("Temperature prior outside support")
    stride = bins or (5 if b == "S" else 9)
    done = 0
    for k in range(0, len(t)-1, stride):
        end = min(k+stride, len(t)-1)
        idx = np.flatnonzero((p[:,1] >= t[k]) & ((p[:,1] < t[end]) | (end+1 == len(t))))
        if not len(idx):
            continue
        first = max(0, end-stride)
        (_, _, f), data = load_band(b, job, t_slice=slice(first, end+1))
        runner = jax.jit(jax.vmap(f, in_axes=(0, None)))
        for j, spectra in map_batch(runner, p[idx], data, batch):
            result[idx[j:j+len(spectra)]] = spectra
        done += len(idx)
        print(b, t[k], t[end], done, len(p), round(time.monotonic()-begin, 1))
        del data, runner, f
        gc.collect()
    if done != len(p):
        raise ValueError("Incomplete temperature partition")
    if dest is not None:
        result.flush()
    return result


def terms(b, p, values, job=None, resolution=300, phase=0., noise="design", field="y"):
    job = job or f"opt{b}1"
    fun, args = likelihood(b, measure(b, noise, field), resolution, phase)
    with np.load(WORK / job / "optics.npz") as f:
        ratios = jnp.asarray(f["ratios"])

    def one(param, planet, arrays, colors):
        return fun(illuminate(planet, colors, param[9], param[F_INDEX[b]]), arrays)
    run = jax.jit(jax.vmap(one, in_axes=(0, 0, None, None)))
    result = []
    for j in range(0, len(p), 256):
        sl = slice(j, j+256)
        u = run(jnp.asarray(p[sl]), jnp.asarray(values[sl], dtype=float), args, ratios)
        result.append(np.asarray(u))
    return np.concatenate(result)


def full(cap, *jobs):
    begin = time.monotonic()
    slots, groups = {}, []
    total = 0
    for job in jobs:
        for model in read(WORK / job / "samples.json"):
            selected = select(job, model, int(cap))
            groups.append(selected)
            step = len(selected[0])
            slots[job+"-"+model] = dict(job=job, model=model, start=total, end=total+step)
            total += step
    p, base, guide = [np.concatenate(q) for q in zip(*groups, strict=True)]
    out = {}
    values = {}
    for b in "GSM":
        path = OUT / (b+".npy")
        spectra = evaluate(b, p, path)
        values[b] = terms(b, p, spectra)
        out[path.name] = digest(path)
        del spectra
    g, s, m = (values[b] for b in "GSM")
    ref = np.concatenate([g, g+s, g+s+m], axis=1)
    if not np.isfinite(ref).all():
        raise ValueError("Nonfinite reference likelihood")
    for name, row in slots.items():
        sl = slice(row["start"], row["end"])
        row.update(stats(ref[sl]+base[sl,None]))
        row["guide_z"] = stats(guide[sl]+base[sl,None])["z"]
        print(name, "z", np.round(row["z"], 3), "ess", np.round(row["ess"]), "peak", np.round(row["peak"], 4))
    file = OUT / "mass.npz"
    np.savez(file, p=p, base=base, guide=guide, logl=ref)
    out[file.name] = digest(file)
    save(OUT / "replay.json", dict(files=out, slots=slots, arms=ARMS, seconds=time.monotonic()-begin))


if __name__ == "__main__":
    full(*sys.argv[1:])
