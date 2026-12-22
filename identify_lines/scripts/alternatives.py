"""Contrast laboratory positions with bounded, empirical single-line changes."""

import sys

import numpy as np
import pandas as pd

from catalog import BASE
from model import Order
from opacity import xs
from pilot import PILOT


def change(model, line, kind, value, original):
    if kind == "strength":
        return (value-1) * original
    if kind == "width":
        b = model.bg
        cross = xs(model.grid, line, BASE, b["temp"], value*b["pressure"], b["h2"], b["wings"])
        return model.units * cross * 5e-4*np.exp(model.p[0]) - original
    if kind == "shift":
        return model.absorption(line.assign(nu=line.nu+value)) - original
    raise ValueError(kind)


def templates(model, rest, candidates):
    bank, labels = [], []
    for row in candidates.itertuples():
        line = model.lines[(model.lines.u == row.u) & (model.lines.l == row.l)]
        if len(line) != 1:
            raise ValueError((row.u, row.l))
        original = model.absorption(line)
        trials = {"strength": [.25, .5, .75, 1.25, 1.5, 2.], "width": [.5, 1.5, 2.],
                  "shift": np.r_[-.75, -.5, -.3, -.2, -.1, -.05, .05, .1, .2, .3, .5, .75]}
        if hasattr(row, "kind"):
            trials = {row.kind: [row.value]}
        for kind, values in trials.items():
            for value in values:
                correction = change(model, line, kind, value, original)
                bank.append(model.response(correction))
                labels.append((rest, row.u, row.l, kind, value))
    return np.column_stack(bank), pd.DataFrame(labels, columns=["target", "u", "l", "kind", "value"])


def scan(model, rest, candidates):
    core = model.mask(rest)
    response, data = templates(model, rest, candidates)
    fixed, physical = model.gains(core, response)
    data["fixed"], data["physical"] = fixed, physical
    data["component"] = model.component
    if model.component == "A":
        local = np.where(core[:, None], response, 0.)
        data = data.assign(**model.rank(core, local))
    return data


def run(component):
    links = pd.read_csv("mceg/evidence/pilot_linked.csv")
    extra = links.loc[links.separate, "rest"].values
    if component == "A":
        lines = pd.read_csv("mceg/evidence/pilot_lines.csv")
        lines = lines[abs(lines.v0) < 35]
    else:
        lines = pd.read_csv("mceg/evidence/shortlist.csv")
    scores = []
    for m, targets in PILOT.items():
        model = Order(component, m, extra)
        for rest in targets:
            frame = scan(model, rest, lines[lines.target == rest])
            scores.append(frame)
            print(frame.nlargest(1, "fixed").to_string(index=False), flush=True)
    result = pd.concat(scores).sort_values("fixed", ascending=False)
    result.to_csv(f"alternative_{component}.csv", index=False, float_format="%.10g")
    if component == "A":
        result.drop_duplicates(["target", "kind"]).to_csv("shortlist.csv", index=False,
                                                         float_format="%.10g")


if __name__ == "__main__":
    run(sys.argv[1])
