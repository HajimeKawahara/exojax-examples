"""Score fixed W2024 corrections and export the paired predictions."""

import sys

import numpy as np
import pandas as pd

from model import Order, updates
from profiles import velocity

PILOT = {118: [1.52085, 1.52595], 120: [1.50227]}


def test(prefix, orders, components, linked=False):
    catalog = pd.read_csv("mceg/evidence/pilot_lines.csv")
    links = pd.read_csv("mceg/evidence/pilot_linked.csv")
    extra = links.loc[links.separate, "rest"].values
    corrections = updates()
    fit, scores, profiles = [], [], []
    for component in components:
        for m, targets in orders.items():
            model = Order(component, m, extra)
            fit.append(model.diagnostics())
            print(fit[-1], flush=True)
            all_large = model.level_response(corrections)
            for rest in targets:
                core = model.mask(rest)
                v = velocity(model.wave, rest, model.rv)
                ids = (links.loc[np.isclose(links.rest, rest), "u"] if linked else
                       catalog.loc[(catalog.target == rest) & catalog.test, "u"])
                candidates = {str(k): model.level_response({k: corrections[k]}) for k in ids}
                candidates["large"] = all_large
                response = np.column_stack(list(candidates.values()))
                gains, direct = model.gains(core, response)
                white, _ = model.gains(core, response, diagonal=True)
                row = dict(component=component, order=m, target=rest, pixels=core.sum())
                result = pd.DataFrame(dict(**row, proposal=list(candidates), fixed=gains,
                                           physical=direct, diagonal=white,
                                           peak=response[core].max(axis=0),
                                           trough=response[core].min(axis=0)))
                if prefix == "train":
                    result = result.assign(**model.rank(core, response))
                scores.append(result)
                profiles.append(pd.DataFrame(dict(**row, v=v[core], flux=model.y[core],
                              sigma=model.sigma[core], baseline=model.ref[core],
                              physical=model.direct[core], delta=all_large[core],
                              primary=response[core, 0])))
    for suffix, data in [("fit", pd.DataFrame(fit)), ("scores", pd.concat(scores)),
                         ("profiles", pd.concat(profiles))]:
        data.to_csv(f"{prefix}_{suffix}.csv", float_format="%.10g", index=False)


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "links":
        test(task, {76: [2.342557515], 116: [1.553363053]}, "AB", linked=True)
    elif task in ("train", "transfer"):
        test(task, PILOT, "A" if task == "train" else "B")
    else:
        raise ValueError(task)
