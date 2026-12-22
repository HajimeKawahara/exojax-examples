"""Compare a wider line catalogue with empirical alternatives selected on A."""

import sys

import numpy as np
import pandas as pd

from alternatives import change
from check_atlas import C
from model import Order

# One test region for overlapping residual lobes. Include adjacent extractions.
GROUP = {1.78667: 1.78675, 1.78683: 1.78675, 1.74223: 1.742305, 1.74238: 1.742305,
         1.56383: 1.56390, 1.56397: 1.56390, 1.51689: 1.516945, 1.51700: 1.516945}
REPEATS = {82: 2.18466, 86: 2.08420, 99: 1.79740, 100: 1.78081, 118: 1.51877}


def options(lines, rest, network, bt2):
    v = C*(1e4/lines.nu/rest-1)
    near = lines[(abs(v) <= 100) & (lines.S >= 2.e-24)]
    strongest = near[abs(v.loc[near.index]) < 35].nlargest(12, "S").index
    for i, row in near.iterrows():
        if row.u in network.index and row.l in network.index:
            shift = network.delta[row.u] - network.delta[row.l]
            v1 = C*(1e4/(row.nu+shift)/rest-1)
            if .03 <= abs(shift) <= 1. and min(abs(v1), abs(v[i])) <= 55:
                yield i, "network", shift
        if i not in strongest:
            continue
        if (row.u, row.l) in bt2:
            offset = bt2[row.u, row.l]-row.nu
            if .03 <= abs(offset) <= 1.:
                yield i, "BT2", offset
        for value in [-.6, -.4, -.3, -.2, -.1, .1, .2, .3, .4, .6]:
            yield i, "shift", value
        for value in [.1, .5, 1.5, 2.]:
            yield i, "strength", value
        for value in [.5, 2.]:
            yield i, "width", value


def test(model, rest, candidates):
    mask = model.mask(rest)
    if mask.sum() < 8:
        return pd.DataFrame()
    rows, bank = [], []
    last = None
    for i, kind, value in candidates:
        if last != i:
            line = model.lines.loc[[i]]
            item = line.iloc[0]
            original = model.absorption(line)
            last = i
        op = "shift" if kind in ("network", "BT2") else kind
        bank.append(model.response(change(model, line, op, value, original)))
        rows.append(dict(target=rest, order=model.m, u=int(item.u), l=int(item.l),
                         S=item.S, nu=item.nu, kind=kind, value=value, pixels=mask.sum()))
    if not bank:
        return pd.DataFrame()
    g = np.column_stack(bank)
    fixed, direct = model.gains(mask, g)
    data = pd.DataFrame(rows).assign(fixed=fixed, direct=direct)
    if model.component == "A":
        data = data.assign(**model.rank(mask, np.where(mask[:, None], g, 0.)))
    return data


def run(prefix, component, orders):
    table = pd.read_csv("table4.csv")
    network = pd.read_csv("mceg/evidence/network.csv", index_col="level")
    bt2 = pd.concat([pd.read_csv(f"data/bt2{b}.dat") for b in ["03500", "04500", "05500"]])
    lookup = bt2.set_index(["u", "l"]).bt2_nu.to_dict()
    if component == "B":
        chosen = pd.read_csv(f"mceg/evidence/{prefix}_chosen.csv")
    results = []
    for m in orders:
        targets = set(table.loc[table.order == m, "rest_um"].replace(GROUP))
        if m in REPEATS:
            targets.add(REPEATS[m])
        model = Order(component, m, list(targets))
        index = model.lines.reset_index().set_index(["u", "l"])["index"]
        for rest in sorted(targets):
            if component == "A":
                candidates = options(model.lines, rest, network, lookup)
            else:
                a = chosen[(chosen.order == m) & (chosen.target == rest)]
                candidates = [(index[row.u, row.l], row.kind, row.value) for row in a.itertuples()]
            result = test(model, rest, candidates)
            if not result.empty:
                results.append(result)
            print(component, m, rest, len(result), flush=True)
    out = pd.concat(results, ignore_index=True)
    out.to_csv(f"{prefix}_{component}.csv", index=False, float_format="%.10g")
    if component == "A":
        best = out.groupby(["order", "target", "kind"]).fixed.idxmax()
        keep = out.index.isin(best) | (out.kind == "network")
        out[keep].to_csv(f"{prefix}_chosen.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], list(map(int, sys.argv[3:])))
