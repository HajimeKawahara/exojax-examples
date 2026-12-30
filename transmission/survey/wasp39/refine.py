"""Evaluate the binned fits on an independently constructed, finer grid."""
import csv
import os
from pathlib import Path
import sys

import jax
import numpy as np

from likelihood import Binned, training
from measure import CASES
from model import load_band, MODELS
from run import WORK


def compare(band, optics):
    out = Path(os.environ["W39_JOB"])
    t = training()
    fit = Binned(t)
    fn, _, args = load_band(band, optics, verify=True)
    evaluate = jax.jit(fn)
    with (out/"change.csv").open("x") as f:
        report = csv.writer(f,lineterminator="\n")
        report.writerow(("model","case","max_abs_ppm","rms_ppm","noise_norm","delta_log_L"))
        for model in MODELS:
            for i, case in enumerate(CASES):
                with np.load(WORK/"fits1"/f"{model}_{case}.npz") as best:
                    spec = {b:best[b] for b in "GSM"}
                    old = fit(list(spec.values()))[i]
                    refined = np.asarray(evaluate(best["p"],args))
                diff = refined - spec[band]
                spec[band] = refined
                new = fit(list(spec.values()))[i]
                metrics = [np.max(np.abs(diff)),np.mean(diff**2)**.5,
                           np.linalg.norm(diff/t["e"+band]),new-old]
                report.writerow((model,case,*(f"{v:.8g}" for v in metrics)))


if __name__ == "__main__":
    compare(*sys.argv[1:])
