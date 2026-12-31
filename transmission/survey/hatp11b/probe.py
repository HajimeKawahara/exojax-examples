"""Cross-check two fitted sampling designs on independent, full-grid donors."""
from itertools import permutations
import sys
import numpy as np
from scipy.special import logsumexp
from nautilus import Sampler
from methods.proposal_coverage.coverage_check import compare

from atmosphere import from_unit, NAMES
from likelihood import ARMS
from trial import WORK, OUT, read, save, digest


def density(sampler,x):
    index = sampler.shell_association(x)
    if (index<0).any():
        raise ValueError("Outside the support of the prior")
    return (np.log(sampler.shell_n)-sampler.shell_log_v)[index]


def load(slot, values):
    def unused(_):
        raise RuntimeError("Only the saved design is used here")
    name = slot["model"]
    root = WORK / slot["job"]
    path = root / (name+".h5")
    if not path.is_file():
        raise FileNotFoundError(path)
    sampler = Sampler(lambda u:u, unused, n_dim=len(NAMES)-(name!="all"), filepath=path, resume=True)
    x = sampler.posterior()[0]
    idx = slice(slot["start"],slot["end"])
    np.testing.assert_allclose(values["base"][idx],-density(sampler,x),rtol=0.,atol=1.e-8)
    np.testing.assert_array_equal(from_unit(x,name),values["p"][idx])
    return sampler,x,values["base"][idx],values["logl"][idx]


def probe(job):
    root = WORK/job
    ref = read(root/"replay.json")
    if digest(root/"mass.npz") != ref["files"]["mass.npz"]:
        raise ValueError("Changed replay")
    with np.load(root/"mass.npz") as f:
        values = dict(f)
    rows = []
    slots = list(ref["slots"].values())
    for name in sorted({s["model"] for s in slots}):
        data = {s["job"]:load(s,values) for s in slots if s["model"]==name}
        for donor,target in permutations(data,2):
            _,x,base,ll = data[donor]
            rate = density(data[target][0],x)
            for k,arm in enumerate(ARMS):
                z = logsumexp(base+ll[:,k])
                for threshold in (.01,.05,.1):
                    check = compare(base,ll[:,k],rate,z,threshold)
                    rows.append(dict(model=name,donor=donor,recipient=target,arm=arm,
                                 threshold=threshold, mass=check.mass_fraction,
                                 expected=check.expected_draws, ess=check.mass_ess))
            print(name,donor,target,max(r["mass"] for r in rows if r["model"]==name))
    save(OUT/"probe.json",dict(job=job,rows=rows))


if __name__ == "__main__":
    probe(sys.argv[1])
