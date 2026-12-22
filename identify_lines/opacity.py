"""Line-by-line opacity on small IGRINS grids, with states kept for perturbations."""

from functools import cache
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import voigt_profile

from exojax.database.cia.api import CdbCIA
from exojax.database.core.broadening import doppler_sigma, gamma_exomol, gamma_natural
from exojax.opacity.opacont import OpaCIA
from exojax.rt.emis import ArtEmisPure

from catalog import BASE, CO, carbon_monoxide, partition, strengths, water
from check_atlas import C, read_order

G = 1e5  # cm/s^2
MMW = 2.30
MASS = {BASE: 18.010565, CO: 27.994915}


@cache
def widths(base, partner):
    from radis.api.exomolapi import make_j2b, make_jj2b, read_broad

    table = read_broad(Path(base.split("__")[0] + f"__{partner}.broad"))
    jmax = 69 if base == BASE else 151  # Largest J in the two state tables.
    a0 = make_j2b(table, jlower_max=jmax)
    if "a1" in table.code.values:
        return np.array(make_jj2b(table, *a0, jupper_max=jmax))
    return np.broadcast_to(np.array(a0)[:, :, None], (2, jmax + 1, jmax + 1))


def line_parameters(lines, base, temp, pressure, h2=0.85):
    nu, a, g, el, jl, ju = (lines[k].values for k in ["nu", "A", "g", "el", "jl", "ju"])
    s = np.asarray([strengths(t, a, g, nu, el, partition(base)) for t in temp])
    gamma = gamma_natural(a)[None, :]
    for partner, fraction in [("H2", h2), ("He", 1-h2)]:
        alpha, n = widths(base, partner)[:, jl, ju]
        gamma = gamma + gamma_exomol(fraction * pressure[:, None], temp[:, None], n, alpha)
    sigma = np.asarray(doppler_sigma(nu, temp[:, None], MASS[base]))
    return nu, s, sigma, gamma


def xs(grid, lines, base, temp, pressure, h2=.85, wings=1.):
    """Accumulate bounded Voigt intervals, avoiding a full line by grid array."""
    result = np.zeros((len(temp), len(grid)))
    if not len(lines):
        return result
    nu, s, sigma, gamma = line_parameters(lines, base, temp, pressure, h2)
    radius = wings * np.select([lines.S >= 1e-24, lines.S >= 1e-25], [10., 4.], 2.)
    lo, hi = np.searchsorted(grid, [nu-radius, nu+radius])
    # Keep dense operations local to a few lines even on long order grids.
    for start in range(0, len(lines), 512):
        sl = slice(start, start + 512)
        sizes = hi[sl] - lo[sl]
        idx = np.repeat(np.arange(len(sizes)), sizes)
        col = np.arange(len(idx)) + (lo[sl] - (np.cumsum(sizes)-sizes))[idx]
        idx += start
        distance = grid[col] - nu[idx]
        for i in range(len(temp)):
            value = voigt_profile(distance, sigma[i, idx], gamma[i, idx]) * s[i, idx]
            result[i] += np.bincount(col, weights=value, minlength=len(grid))
    return result


@cache
def cia(partner):
    return CdbCIA(f"data/H2-{partner}_2011.cia", nurange=[3900., 6900.])


def water_lines(grid, cutoff=1e-26, wings=1.):
    lower, upper = grid[0] - 10*wings, grid[-1] + 10*wings
    frames = []
    for b in range(int(lower // 100), int(upper // 100) + 1):
        frame = water(b, cutoff)
        frames.append(frame[frame.nu.between(lower, upper)])
    return pd.concat(frames, ignore_index=True)


def background(order, component, t0, alpha=.10, layers=24, step=.75,
               cutoff=1e-26, wings=1., h2=.85):
    wave, *_, rv = read_order(component, order)
    lo, hi = 1e4 * (1 + rv/C) / wave[[-1, 0]]
    grid = lo * np.exp(np.arange(-80., C*np.log(hi/lo)+81., step) / C)
    art = ArtEmisPure(.003, 40., layers, nu_grid=grid, nstream=4)
    pressure = np.asarray(art.pressure)
    temp = np.maximum(t0 * pressure**alpha, 750.)
    cont = np.zeros((layers, len(grid)))
    for partner, fraction in [("H2", .85), ("He", .15)]:
        logac = OpaCIA(cia(partner), grid).logacia_matrix(temp)
        cont += np.asarray(art.opacity_profile_cia(logac, temp, .85, fraction, MMW, G))
    cloud = np.asarray(2 * art.dParr * pressure)[:, None]
    data = dict(grid=grid, temp=temp, pressure=pressure, cia=cont, cloud=cloud,
                cutoff=cutoff, wings=wings, h2=h2)
    co = carbon_monoxide()
    co = co[co.nu.between(lo-15*wings, hi+15*wings) & (co.S >= cutoff)]
    for name, lines, base in [("h2o", water_lines(grid, cutoff, wings), BASE),
                              ("co", co, CO)]:
        cross = xs(grid, lines, base, temp, pressure, h2, wings)
        data[name] = np.asarray(art.opacity_profile_xs(cross, np.ones(layers), MMW, G))
        print(component, order, name, len(lines), len(grid), cross.max(), flush=True)
    if not all(np.isfinite(v).all() and np.min(v) >= 0 for v in data.values()):
        raise ValueError("Invalid background")
    return data


if __name__ == "__main__":
    prefix, components, *orders = sys.argv[1:]
    for component in components:
        for m in orders:
            values = background(int(m), component, 1300. if component == "A" else 1220.)
            np.savez(f"{prefix}_{component}{m}.npz", **values)
