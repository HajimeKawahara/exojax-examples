"""Repeat the two laboratory predictions under alternative atmospheric assumptions."""

import sys
import numpy as np
import pandas as pd

from model import Order, updates
from opacity import background


def compare(setting, component, m):
    t0 = 1300. if component == "A" else 1220.
    params = {"warm": dict(t0=t0+100, alpha=.07), "cool": dict(t0=t0-100, alpha=.13),
              "fine": dict(t0=t0, layers=40, step=.5, cutoff=3e-27, wings=1.5),
              "h2": dict(t0=t0, h2=1.)}
    rest, level = {118: (1.52085, 153353), 120: (1.50227, 332907)}[m]
    links = pd.read_csv("mceg/evidence/pilot_linked.csv")
    extra = links.loc[links.separate, "rest"].values
    b = background(m, component, **params[setting])
    model = Order(component, m, extra, b)
    response = model.level_response({level: updates()[level]})
    core = model.mask(rest)
    gain, direct = model.gains(core, response[:, None])
    return dict(**model.diagnostics(), setting=setting, target=rest, level=level,
                fixed=gain[0], physical=direct[0], peak=np.max(response[core]),
                trough=np.min(response[core]))


if __name__ == "__main__":
    setting = sys.argv[1]
    rows = []
    for m in (118, 120):
        for component in "AB":
            rows.append(compare(setting, component, m))
            pd.DataFrame(rows).to_csv(f"{setting}.csv", index=False, float_format="%.10g")
