"""Separate chemical predictions on the measured means from their finer structure."""
import json
import os
from pathlib import Path

import numpy as np

from forecast import ROOT, read
from increment import decomposition
from observations import Observation, inputs, matched, means, total


def states(sampling):
    models, costs, vmr = {}, {}, {}
    for prefix in ("chem", "colored"):
        job = prefix + sampling
        d = read(job + "/chemistry.npz")
        for k, entry in json.loads((ROOT / job / "result.json").read_text())["metrics"].items():
            assert d[k+"_status"] > 0
            models[k], costs[k] = d[k+"_y"], entry["value"]
            vmr[k] = np.log10(d[k+"_vmr"][3]).tolist()
    return models, costs, vmr


if __name__ == "__main__":
    path = Path(os.environ["MCEG_RESULT"])
    g, y = inputs(), np.load(ROOT/"score/released.npy")
    ref = "sulfurColor"
    models, low, log_low = states("Means")
    _, high, log_high = states("Native")
    pairs = [(ref, k) for k in models if k != ref]
    report, metrics = {}, {}
    for law in ("correlated", "formal", "broad", "base", "ld"):
        c = total(g, law)
        for tag, coverage in (("", 0.), ("_strict", .99)):
            bins, cols = matched(g, coverage)
            obs = Observation(y, c, g["wave"], mask=cols)
            result = decomposition(obs, means(g, c, bins), models, pairs)
            report[law + tag] = {k: result["contrasts"][ref+"-"+k]["additional"] for _, k in pairs}
    rows = {}
    for _, k in pairs:
        a, b = low[k]-low[ref], high[k]-high[ref]
        extra = 2.*report["correlated"][k]["gain"]
        rows[k] = dict(means=a, extra=extra, refit=b-a-extra, columns=b)
        metrics[k] = dict(value=extra, unit="deviance")
    data = dict(deltas=rows, contrasts=report, pressure_bar=read("isoMeans/fits.npz")["pressure"].tolist(),
                log_methane=dict(means=log_low, columns=log_high))
    path.with_name("chemistry.json").write_text(json.dumps(data, indent=2))
    path.write_text(json.dumps(dict(summary="Additional support for local equilibrium with sulfur conversion relative to other chemical fits. Exploratory.", metrics=metrics)))
