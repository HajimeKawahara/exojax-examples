"""Count paired outcomes of unlisted predictions without pooling the two methods."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("mceg/evidence")
KEY = ["order", "target", "method", "levels"]


def pairs():
    plans = pd.concat(pd.read_csv(p) for p in ROOT.glob("new*_plan.csv"))
    tests = pd.concat(pd.read_csv(p) for p in ROOT.glob("new*_predictions.csv"))
    assert plans.order.nunique() == tests.order.nunique() == 46
    assert tests.groupby(KEY).size().eq(2).all()
    group = tests[(tests.role == "outside") & ~tests.prior_level]
    targets = np.sort(group.target.unique())
    assert len(targets) == len(group[["order", "target"]].drop_duplicates())
    assert np.all(np.diff(np.log(targets))*299792.458 > 100.)
    print(len(plans[["order", "target"]].drop_duplicates()), len(tests)//2, len(targets))
    d = group.pivot(index=KEY, columns="component",
                    values=["fixed", "direct", "opposite", "sensitivity", "clear"])
    assert np.isfinite(d).all().all()
    net = pd.read_csv(ROOT/"network.csv", index_col="level")
    good = net[(net.status == "exact") & (net.n >= 2) & (net.factor > 0)
               & (net.unc*net.factor <= .05)].index
    out = d.copy()
    out.columns = [f"{name}_{c}" for name, c in d.columns]
    out = out.reset_index()
    out["connected"] = [all(int(k) in good for k in s.split()) for s in out.levels]
    out["sensitive"] = ((d.sensitivity >= 1.) & (d.clear >= .5)).all(axis=1).values
    out["both"] = (d.fixed > 0).all(axis=1).values
    out["both_direct"] = (d.direct > 0).all(axis=1).values
    out["reverse"] = (d.opposite > 0).all(axis=1).values
    out["beats_reverse"] = (d.fixed > d.opposite).all(axis=1).values
    out["consistent"] = out.both & out.both_direct & out.beats_reverse
    return out


if __name__ == "__main__":
    result = pairs()
    result.to_csv("outside.csv", index=False, float_format="%.10g")
    rows = []
    for method, data in result.groupby("method"):
        for scope, sample in [("all", data), ("sensitive", data[data.sensitive]),
                              ("sensitive_connected", data[data.sensitive & data.connected])]:
            row = sample[["both", "both_direct", "reverse", "beats_reverse", "consistent"]].sum()
            rows.append(dict(method=method, scope=scope, windows=len(sample),
                             orders=sample.order.nunique(), **row))
    pd.DataFrame(rows).to_csv("outside_counts.csv", index=False)
