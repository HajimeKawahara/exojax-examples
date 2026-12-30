"""Test tail integration using only a stored forecast and its fixed directions."""
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import log_ndtr, logsumexp

from forecast import threshold
from measure import CASES, GASES
from run import WORK
from score import read_forecast, table


def evaluate(lock):
    _,f = read_forecast(WORK/lock)
    rows = []
    for i,gas in enumerate(GASES[:5]):
        for j,case in enumerate(CASES):
            a,w = f["null_"+gas][:,j],f["weight_"+gas][:,j]
            b,u = f["full"][:,i,j,0],f["wfull"][:,j]
            probes = {"critical":threshold(a,w),"signal_mean":u@b,"signal95":threshold(b,u,.05)}
            for name,q in probes.items():
                keep = w>0
                terms = np.log(w[keep])+log_ndtr(a[keep]-q)
                tail = logsumexp(terms)
                r = np.exp(terms-tail)
                if name=="critical":
                    np.testing.assert_allclose(tail,np.log(.002),atol=1.e-9,rtol=0.)
                rows.append((gas,case,name,q-w@a,tail,1./(r@r),r.max()))
    table(Path(os.environ["W39_JOB"]),"tail_support.csv",
          "gas case probe centered_threshold log_tail tail_ess tail_peak",rows)


if __name__=="__main__":
    evaluate(sys.argv[1])
