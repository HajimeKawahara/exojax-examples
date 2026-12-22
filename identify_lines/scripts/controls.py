"""Repeat the A selection on translated templates and transfer the winner to B."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import toeplitz

from alternatives import templates
from model import Order, updates
from pilot import PILOT


def gains(model, rest, candidates, level):
    core = model.mask(rest)
    pixels = np.flatnonzero(core)
    assert np.all(np.diff(pixels) == 1)
    size = len(pixels)
    response, labels = templates(model, rest, candidates)
    if level:
        response = np.column_stack([response, model.level_response({level: updates()[level]})])
    # Keep the gap pattern, control residuals and local uncertainties. Translation
    # is in native pixels. The full pilot cores have no missing data.
    starts = np.r_[pixels[0], np.flatnonzero(sliding_window_view(model.keep, size).all(1))]
    idx = starts[:, None] + np.arange(size)
    inv = 1/model.sigma[idx]
    r = (model.y-model.ref)[idx] * inv
    precision = np.linalg.inv(toeplitz(np.pad(model.rho, (0, size-len(model.rho)))))
    g = response[core]
    linear = 2*((r @ precision)*inv) @ g
    quadratic = (precision*inv[:, None]*inv[:, :, None]).reshape(len(idx), -1) @ (
        g[:, None]*g[None, :]).reshape(size*size, -1)
    result = linear - quadratic
    np.testing.assert_allclose(result[0], model.gains(core, response)[0], atol=1e-8)
    return starts-pixels[0], result, labels, size


def main():
    links = pd.read_csv("mceg/evidence/pilot_linked.csv")
    extra = links.loc[links.separate, "rest"].values
    catalog = pd.read_csv("mceg/evidence/pilot_lines.csv")
    output = []
    for m, targets in PILOT.items():
        models = [Order(c, m, extra) for c in "AB"]
        for rest in targets:
            level = {1.52085: 153353, 1.50227: 332907}.get(rest)
            selected = catalog[(catalog.target == rest) & (abs(catalog.v0) < 35)]
            oa, a, labels, sa = gains(models[0], rest, selected, level)
            ob, b, other, sb = gains(models[1], rest, selected, level)
            assert labels.equals(other)
            offsets, ia, ib = np.intersect1d(oa, ob, return_indices=True)
            a, b = a[ia], b[ib]
            core = offsets == 0
            count, last = 0, -np.inf
            for x in offsets[~core]:
                if x-last >= max(sa, sb):
                    count, last = count+1, x
            winner = np.argmax(a[:, :len(labels)], axis=1)
            choices = {"search": winner}
            if level:
                choices[str(level)] = np.full(len(a), len(labels))
            for name, indices in choices.items():
                aa = a[np.arange(len(a)), indices]
                bb = b[np.arange(len(b)), indices]
                row = dict(target=rest, test=name, shifts=len(a)-1, disjoint=count)
                for key, values in [("A", aa), ("B", bb), ("sum", aa+bb)]:
                    observed, = values[core]
                    null = values[~core]
                    row[key] = observed
                    row[key+"_p95"] = np.quantile(null, .95)
                    row[key+"_max"] = np.max(null)
                    row[key+"_exceed"] = (null >= observed).sum()
                print(row, flush=True)
                output.append(row)
    pd.DataFrame(output).to_csv("shifted.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
