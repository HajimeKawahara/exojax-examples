"""Keep independent estimates separate and average integrals before taking odds."""
import json

import numpy as np
from methods.shared_evidence.integrals import summarize

from measure import GASES
from run import WORK, digest

MODELS = ("all", *GASES[:5])


def draws(jobs, model):
    records = []
    for job in jobs:
        root = WORK/job
        entry = json.loads((root/"replay.json").read_text())[model]
        path = root/f"{model}.npz"
        if digest(path) != entry["sha256"]:
            raise ValueError(f"Changed predictions in {path}")
        with np.load(path) as f:
            records.append(dict(f))
    p, log_base, pred, ll = (np.concatenate([r[key] for r in records])
                             for key in ("p","log_base","pred","ll"))
    if len(np.unique(p,axis=0)) != len(p):
        raise ValueError("Repeated parameter vectors across pooled draws.")
    lengths = [len(r["p"]) for r in records]
    run = np.repeat(np.arange(len(jobs)), lengths)
    return p, log_base-np.log(len(jobs)), pred, ll, run


def mixtures(jobs, n):
    for model in MODELS:
        p, base, pred, ll, _ = draws(jobs, model)
        est = summarize(ll+base)
        yield model, p, pred[:, :n], est
