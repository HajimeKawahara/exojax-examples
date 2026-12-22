"""Apply the same laboratory screen to new orders without choosing shifts on B."""

import sys

import numpy as np
import pandas as pd

from catalog import select
from model import Order, updates
from profiles import velocity


def measure(model, rest, proposals):
    core = model.mask(rest)
    if core.sum() < 8:
        return pd.DataFrame()
    response = np.column_stack(list(proposals.values()))
    gain, direct = model.gains(core, response)
    independent, _ = model.gains(core, response, diagonal=True)
    row = dict(component=model.component, order=model.m, target=rest, pixels=core.sum())
    out = pd.DataFrame(dict(**row, proposal=list(proposals), fixed=gain, physical=direct,
                            diagonal=independent, peak=response[core].max(axis=0),
                            trough=response[core].min(axis=0)))
    if model.component == "A":
        out = out.assign(**model.rank(core, np.where(core[:, None], response, 0.)))
    return out


def screen(model, targets):
    changes = updates()
    lines = select(targets, model.lines)
    all_large = model.level_response(changes)
    scores, profiles = [], []
    for rest in targets:
        test = lines[(lines.target == rest) & lines.test]
        ids = sorted(set(np.r_[test.u, test.l]).intersection(changes))
        proposals = {str(k): model.level_response({k: changes[k]}) for k in ids}
        proposals["large"] = all_large
        out = measure(model, rest, proposals)
        if out.empty:
            continue
        scores.append(out)
        core = model.mask(rest)
        v = velocity(model.wave, rest, model.rv)
        for k, response in proposals.items():
            profiles.append(pd.DataFrame(dict(component=model.component, order=model.m,
                            target=rest, proposal=k, v=v[core], flux=model.y[core],
                            ref=model.ref[core], direct=model.direct[core],
                            sigma=model.sigma[core], delta=response[core])))
    return scores, profiles, lines[lines.test]


def run(prefix, orders):
    table = pd.read_csv("table4.csv")
    extra = []
    for group in ["pilot", "kprior"]:
        links = pd.read_csv(f"mceg/evidence/{group}_linked.csv")
        extra.extend(links.loc[links.separate, "rest"])
    scores, profiles, fits, tests = [], [], [], []
    for c in "AB":
        for m in orders:
            model = Order(c, m, extra)
            fit = model.diagnostics()
            fits.append(fit)
            print(c, m, fit["controls"], fit["rms_direct"], flush=True)
            targets = table.loc[table.order == m, "rest_um"].values
            s, p, t = screen(model, targets)
            scores.extend(s)
            profiles.extend(p)
            if c == "A":
                tests.append(t.assign(order=m))
    for suffix, frame in [("scores", pd.concat(scores)), ("fit", pd.DataFrame(fits)),
                          ("tests", pd.concat(tests)), ("profiles", pd.concat(profiles))]:
        frame.to_csv(f"{prefix}_{suffix}.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    run(sys.argv[1], list(map(int, sys.argv[2:])))
