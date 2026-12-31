"""Specified physical states for interpolation checks and synthetic injections."""
import sys
import time
import gc
import jax
import jax.numpy as jnp
import numpy as np

from atmosphere import START, GASES, load_band
from trial import WORK, OUT, read, save, digest


def states(grid):
    temperatures = (500, 670, 840, 1010, 1180, 1350)
    points = {}
    for t in temperatures:
        for key in ["base", "deep", "high"]:
            p = START.copy()
            p[1] = t
            if key == "deep":
                p[2] = -.25
                p[3:9] = [-3., -4., -2., -5., -6., -5.]
            elif key == "high":
                p[2] = -5.5
                p[3:9] = [-2., -2., -3., -3., -5., -5.]
            points[key+str(t)] = p
    if grid == 1:
        points["reference"] = START
        for i, gas in enumerate(GASES[:5]):
            p = START.copy()
            p[i+3] = -np.inf
            points["omit"+gas] = p
        for key in ["wider", "variable", "haze", "gradient", "methane"]:
            p = START.copy()
            if key == "wider":
                p[2] = -8.6
                p[3:6] = [-1.4, -3., -4.]
            if key == "variable":
                p[2] -= .6
            if key == "methane":
                p[6] = -3.
            points[key] = p
    return points


def run(b, grid):
    job = "opt"+b+str(grid)
    meta = read(WORK / job / "response.json")
    folder = WORK / meta["lines"] / "lines"
    temps = np.array(read(folder / "grid.json")["temps"])
    begin = time.monotonic()
    table = states(grid)
    result = {}
    direct = []
    for t in sorted(set(p[1] for p in table.values())):
        i = np.clip(np.searchsorted(temps, t)-1, 0, len(temps)-2)
        sel = slice(i, i+2)
        (hi, sample, fw), data = load_band(b, job, t_slice=sel)
        fast = jax.jit(fw)
        for key, p in table.items():
            if t != p[1] or key == "gradient":
                continue
            if key == "haze":
                def dust(p, data):
                    return sample(hi(p, data, haze=2.e-26), data)
                result[key] = np.asarray(jax.jit(dust)(p, data))
            else:
                result[key] = np.asarray(fast(p, data))
            if key == "reference":
                def accurate(par, args):
                    d, full = hi(par, args, reference=True)
                    return sample(d, args), sample(full, args)
                ref = jax.jit(accurate)
                exact, _ = ref(p, data)
                free = p.copy()
                free[2] = 0.
                _, exo = ref(free, data)
                direct = [float(np.max(abs(result[key]-exact))), float(np.max(abs(fast(free, data)-exo)))]
                print("direct", b, direct)
        if "colors" not in result:
            result["colors"] = np.asarray(data[-1])
        print(b, grid, t, round(time.monotonic()-begin, 1))
        del data, fast, fw, hi, sample
        jax.clear_caches()
        gc.collect()
    if grid == 1:
        # Vary layer temperatures by 10 K per pressure decade, staying inside the table.
        (hi, sample, _), data = load_band(b, job, t_slice=slice(12,17))
        def gradient(p, data):
            return sample(hi(p, data, gradient=10.), data)
        result["gradient"] = np.asarray(jax.jit(gradient)(table["gradient"], data))
    if not all(np.all(np.isfinite(x)) for x in result.values()):
        raise ArithmeticError("Invalid reference spectrum")
    dest = OUT / "cases.npz"
    np.savez(dest, **result)
    save(OUT / "fixture.json", dict(band=b, grid=grid, direct=direct, cases=list(result),
                                    sha256=digest(dest), seconds=time.monotonic()-begin))


if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]))
