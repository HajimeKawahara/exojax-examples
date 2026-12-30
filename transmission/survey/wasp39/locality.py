"""Test whether a single bin explains the registered GS projection."""
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr

from detail import Detail
from measure import GASES
from posterior import draws
from run import WORK
from score import read_forecast, table
from sensitivity import opened


def evaluate(lock):
    out = Path(os.environ["W39_JOB"])
    _,t = opened()
    jobs,f = read_forecast(WORK/lock)
    d = Detail(t)
    det = t["det"][d.start]
    rows = []
    for k,gas in enumerate(GASES[:5]):
        _,_,mu,_,_ = draws(jobs,gas)
        v = f["filters"][k,1,0]
        use = f["weight_"+gas][:,1]>0.
        weight = f["weight_"+gas][use,1]
        energy = np.add.reduceat(v*v,d.start)
        full = f["null_"+gas][use,1]
        pred = np.vstack([np.add.reduceat(mu[i,:len(v)]*(v/d.e),d.start,axis=1)
                          for i in np.array_split(np.flatnonzero(use),48)])
        np.testing.assert_allclose(pred.sum(1),full,atol=1.e-8,rtol=0.)
        obs = np.add.reduceat(v*d(t["yG"]),d.start)
        # Removing an entire disjoint bin preserves orthogonality to every training mean.
        null = full[:,None]-pred
        diff = (null-(obs.sum()-obs))/np.sqrt(1.-energy)
        tail = weight@ndtr(diff)
        row = [gas,energy.max(),tail.max(),np.count_nonzero(tail>=.002)]
        for mask in (det==0,det==1):
            sd = np.sqrt(energy[mask].sum())
            delta = (obs[mask].sum()-pred[:,mask].sum(1))/sd
            row.extend((sd**2,weight@delta,weight@ndtr(-delta)))
        rows.append(row)
    table(out,"locality.csv","gas max_bin_energy max_tail_removed bins_above_threshold "
          "NRS1_energy NRS1_z NRS1_tail NRS2_energy NRS2_z NRS2_tail",rows)


if __name__=="__main__":
    evaluate(sys.argv[1])
