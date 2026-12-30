"""Probe lost modes in the pilot with a separate integration of the same target."""
import csv
import os
from pathlib import Path
import sys

import numpy as np
from nautilus import Sampler
from scipy.special import logsumexp
from methods.proposal_coverage.coverage_check import compare

from run import WORK


def load(job, model):
    def unused(_):
        raise RuntimeError("This diagnostic is read-only.")
    s = Sampler(lambda u:u, unused, n_dim=10-(model!="all"),
                filepath=WORK/job/f"{model}.h5",resume=True)
    x = s.posterior()[0]
    d = dict(np.load(WORK/job/f"{model}.npz"))
    np.testing.assert_allclose(d["log_base"],-density(s,x),rtol=0.,atol=1.e-8)
    return s,x,d["log_base"],d["guide"]


def density(s,x):
    j = s.shell_association(x)
    if (j<0).any():
        raise ValueError("Outside prior support.")
    return (np.log(s.shell_n)-s.shell_log_v)[j]


def probe(donor,recipient,*models):
    with (Path(os.environ["W39_JOB"])/"coverage.csv").open("x") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow("model case donor_z recipient_z cutoff mass_fraction expected_draws outside_log_fraction mass_ess draws_ess".split())
        for model in models:
            _,x,base,ll = load(donor,model)
            s,_,v,g = load(recipient,model)
            rate = density(s,x)
            targets = ["G"] if ll.shape[1]==1 else ["GS","GSM"]
            for j,case in enumerate(targets):
                z = logsumexp(base+ll[:,j])
                k = ("G","GS","GSM").index(case) if g.shape[1]==3 else j
                for cutoff in (.01,.1):
                    stats = compare(base,ll[:,j],rate,z,threshold=cutoff)
                    w.writerow((model,case,z,logsumexp(v+g[:,k]),cutoff,*stats))


if __name__ == "__main__":
    probe(*sys.argv[1:])
