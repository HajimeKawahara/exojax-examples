"""Distinguish front displacement from temperature differences at the same front."""

import argparse
import json
from pathlib import Path

import numpy as np

import _rce_p8_checked_column_2026_12_15 as checked
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


def geometry(saved, t):
    faces = np.asarray(saved["variant_case"]["pressure_boundaries_bar"])
    i = 1+int(np.argmin(np.diff(np.log(t[:-1]))))
    end = 25+16*saved["pressure_refinement_factor"]
    require(len(t) == len(faces) and 25 < i < end and np.all(np.diff(faces) > 0.), "Changed window")
    return np.log(faces), i, end


def compare(left, right):
    """Integrate over the exact union of log-pressure cell faces."""
    a, x = left
    b, y = right
    g, i, u = geometry(a, x)
    h, j, v = geometry(b, y)
    require(np.array_equal(g[[0, 25, u, -1]], h[[0, 25, v, -1]])
            and a["model_fingerprint"] == b["model_fingerprint"]
            and a["fixed_parameters"] == b["fixed_parameters"], "Unpaired atmospheres")

    def integrate(f, r):
        raw = np.unique(np.r_[f, r])
        raw = raw[(raw >= max(f[0], r[0])) & (raw <= min(f[-1], r[-1]))]
        edges = raw[np.r_[True, np.diff(raw) > 64*np.finfo(float).eps]]
        center = .5*(edges[1:]+edges[:-1])
        dx = x[np.searchsorted(f, center)-1] - y[np.searchsorted(r, center)-1]
        w = np.diff(edges)
        squared = w*dx**2
        inside = (center >= min(f[i], r[j])) & (center < max(f[i], r[j]))
        return dict(maximum_K=float(np.max(abs(dx))), rms_K=float(np.sqrt(squared.sum()/w.sum())),
                    fraction_between_fronts=float(squared[inside].sum()/squared.sum()) if squared.sum() else 0.)

    # Change only the face coordinates for a shape diagnostic. The physical
    # pressure comparison above stays unchanged and uses the original cells.
    def place(f, k, end, location):
        moved = f.copy()
        moved[25:end+1] = np.interp(f[25:end+1], f[[25, k, end]], [f[25], location, f[end]])
        require(moved[k] == location and np.all(np.diff(moved) > 0.), "Incorrect alignment")
        return moved

    raw = integrate(g, h)
    shifted = [integrate(g, place(h, j, v, g[i])), integrate(place(g, i, u, h[j]), h)]
    rigid = integrate(g-g[i], h-h[j])
    require(all(r["fraction_between_fronts"] == 0. for r in [*shifted, rigid]), "Alignment failed")
    if g[i] == h[j]:
        require(shifted == [raw, raw], "Displaced a coincident front")
    return dict(layers=[len(x)-1, len(y)-1], indices=[i, j], pressure_bar=np.exp([g[i], h[j]]).tolist(),
                log_shift=float(h[j]-g[i]), signed_drops_K=[float(x[i]-x[i-1]), float(y[j]-y[j-1])],
                physical=raw, aligned_to_first=shifted[0], aligned_to_second=shifted[1],
                rigid_on_shared_interval=rigid)


def review():
    study = read(checked.ARCHIVE)
    require(pin(checked.ARCHIVE)["sha256"] == checked.REVIEW, "Changed study")
    labels, archive = {}, {}
    for item in map(pin, (__file__, checked.ARCHIVE, checked.__file__, checked.common.__file__,
                          checked.common.analysis.__file__, checked.common.SUMMARY)):
        archive[str(verify(item).relative_to(ROOT))] = item["sha256"]
    for description, saved, t in checked.common.roots():
        for item in (description["source"], description["audit"]):
            key = str(verify(item).relative_to(ROOT))
            require(study["archive"][key] == item["sha256"], "Source was not part of the December replay")
            archive[key] = item["sha256"]
        labels[description["branch"], description["layers"]] = saved, t
    rows = []
    for r in study["pressure"]:
        left, right = (labels[r["branch"], n] for n in r["layers"])
        item = compare(left, right)
        require(item["layers"] == r["layers"] and abs(item["physical"]["maximum_K"]-r["maximum_cell_K"]) < 1.e-9,
                "The raw common grid comparison changed")
        rows.append(dict(branch=r["branch"], maximum_sigma=r["maximum_sigma"], **item))
    require(len(rows) == len(labels) == 6, "Missing comparison")
    return dict(schema="exojax.p8-grid-displacement/1", archive=archive, comparisons=rows,
                scope="Temperature is constant in each cell. Only the alignment diagnostic moves cell faces.",
                pressure_grid_convergence_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = review()
    with args.output.open("x") as stream:
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False), file=stream)
