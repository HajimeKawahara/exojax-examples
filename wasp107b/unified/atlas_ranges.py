"""Separate the spread of five published fits before and after visit corrections."""
import csv
import json
import os
from pathlib import Path

import numpy as np

U = Path("work/unified")
LABELS = ("Short", "Stock", "Source", "Slope", "Zero")
COLUMNS = ("planet", "centered", "star", "calibration", "prediction")
N = dict(SOSS=110, F322W2=100, G395H=3020, F444W=77, MIRI=58)


def tables():
    for name in LABELS:
        with (U/("u"+name+"Atlas")/"channels.csv").open() as fp:
            rows = list(csv.reader(fp))
        assert rows[0][1:] == ["micron", "data_ppm", "sd_ppm", "planet_ppm",
                               "stellar_change_ppm", "calibration_ppm", "model_ppm",
                               "residual_ppm"]
        assert len(rows) == 3366
        data = {}
        for k, size in N.items():
            a = np.array([r[1:] for r in rows[1:] if r[0] == k], float)
            assert a.shape == (size, 8) and np.isfinite(a).all()
            np.testing.assert_allclose(a[:, 3:6].sum(1), a[:, 6], rtol=0, atol=1e-7)
            np.testing.assert_allclose(a[:, 6] + a[:, 7], a[:, 1], rtol=0, atol=1e-7)
            data[k] = a
        yield data


def ranges(samples, k):
    f = np.stack([s[k] for s in samples])
    for d in f[1:]:
        np.testing.assert_array_equal(d[:, :3], f[0, :, :3])
    p = f[:, :, 3]
    centered = p - p.mean(axis=1, keepdims=True)
    values = (p, centered, f[:, :, 4], f[:, :, 5], f[:, :, 6])
    return {label: [np.median(r), r.max(), f[0, r.argmax(), 0]]
            for label, x in zip(COLUMNS, values) for r in [np.ptp(x, axis=0)]}


if __name__ == "__main__":
    dest = Path(os.environ["MCEG_RESULT"])
    all_fits = list(tables())
    groups = dict(chemistry=[0, 1, 2], observation=[0, 3, 4])
    report = dict(fields=["median_ppm", "maximum_ppm", "peak_um"])
    for key, ix in groups.items():
        samples = [all_fits[i] for i in ix]
        report[key] = dict(atlases=[LABELS[i] for i in ix],
                           visits={k: ranges(samples, k) for k in N})
    dest.with_name("ranges.json").write_text(json.dumps(report, allow_nan=False))
    dest.write_text(json.dumps(dict(summary="Compare planet, star, calibration and combined depths across the five full predictions. Descriptive differences on identical rows.")))
