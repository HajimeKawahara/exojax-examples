"""Reconstruct water term differences without any IGRINS-band input lines."""

from collections import defaultdict
from heapq import heappop, heappush
from zipfile import ZipFile

import numpy as np
import pandas as pd

from catalog import states

SCALE = {"cm-1": 1., "kHz": 1.e-3/29979.2458, "MHz": 1./29979.2458, "THz": 1.e6/29979.2458}


def measurements(net):
    labels = {tuple(map(int, row.labels.split())): i for i, row in net.iterrows()}
    assert len(labels) == len(net)
    with ZipFile("data/W2024.zip") as archive:
        units = {f[0]: SCALE[f[1]] for s in archive.read("W2024/W2024_segments.txt").decode().splitlines()
                 if "%" not in s and len(f := s.split()) >= 2}
        with archive.open("W2024/W2024_transitions.txt") as stream:
            for line in stream:
                f = line.split()
                if len(f) < 16 or b"%" in line:
                    continue
                tag = f[15].decode()
                factor = units[tag.split(".")[0]]
                nu = float(f[0])*factor
                u, l = (labels.get(tuple(map(int, f[i:i+6]))) for i in (3, 9))
                if u and l:
                    yield u, l, nu, abs(float(f[1]))*factor, abs(float(f[2]))*factor, tag


def paths(net, clean):
    # The ortho and para graphs each have their own zero. Only differences
    # within a spin species are used. No virtual ortho-para links are needed.
    z = states()
    queue = [(0., i, z["pok"][i], "") for i in (1, 2809)]
    best, rows = set(), []
    while queue:
        cost, u, energy, route = heappop(queue)
        if u in best:
            continue
        best.add(u)
        rows.append(dict(level=u, energy=energy, rss=np.sqrt(cost), path=route.strip()))
        for v, delta, unc, tag in clean[u]:
            if v not in best:
                assert net.at[u, "symmetry"][0] == net.at[v, "symmetry"][0]
                heappush(queue, (cost+unc**2, v, energy+delta, route+" "+tag))
    frame = pd.DataFrame(rows)
    frame["offset"] = frame.energy-z["pok"][frame.level]
    frame["difference"] = frame.offset-frame.level.map(net.delta)
    return frame


if __name__ == "__main__":
    net = pd.read_csv("mceg/evidence/network.csv", index_col="level")
    edges = pd.DataFrame(measurements(net), columns=["u", "l", "signed_nu", "input", "adjusted", "tag"])
    edges.to_csv("edges.dat", index=False, float_format="%.12g")
    frames = []
    for mode in ("clean", "cold"):
        graph = defaultdict(list)
        for u, l, nu, initial, adjusted, tag in edges.itertuples(index=False):
            if (u, l) == (2809, 1):  # Spin-origin link 20ToFuSiCs_S2.1
                continue
            if nu <= 0 or 4000 <= nu <= 6800 or tag.startswith("24virt") or "!V" in tag or "@D" in tag:
                continue
            if mode == "cold" and any(x in tag for x in (":H", "oD", "pD")):
                continue
            unc = max(initial, adjusted)
            if 0 < unc <= .05:
                graph[l].append((u, nu, unc, "+"+tag))
                graph[u].append((l, -nu, unc, "-"+tag))
        d = paths(net, graph).assign(mode=mode)
        frames.append(d)
        print(mode, len(d), np.quantile(abs(d.difference), [.5, .95]))
    pd.concat(frames).to_csv("outside.dat", index=False, float_format="%.12g")
