"""Check the competing-forecast diagnostic without observations or opacity files."""
import os
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import logit, ndtr, ndtri
from methods.contrast_update.contrasts import update

from score import table
from support_risk import risk


def check():
    rows = []
    n, separation, size = 2048, 5., 4097
    log_w = np.full(n,-np.log(n))
    noise = ndtri((np.arange(size)+.5)/size)
    for rare in (1,20):
        # Equal base weights, two possible predictions. w is the rare group's mass.
        pred = np.zeros((n,1))
        pred[:rare] = separation
        f = rare/n
        root = brentq(lambda w: w*w/rare+(1.-w)**2/(n-rare)-1./200.,f,1.)
        threshold = min(root,.05*rare)
        cut = .5*separation+(logit(threshold)-logit(f))/separation
        for sign in (-1,1):
            result = update(log_w,[cut+sign*.01],pred,[[1.]])
            assert (result.ess<200 or result.peak>.05)==(sign==1)
        for mean in (0.,separation):
            expected = ndtr(mean-cut)
            actual = risk(log_w,pred,(noise+mean)[:,None])[-1]
            assert abs(actual-expected)<=.5/size
            rows.append((rare,mean,cut,expected,actual))
    return rows


if __name__=="__main__":
    values = check()
    print(values)
    if "W39_JOB" in os.environ:
        table(Path(os.environ["W39_JOB"]),"risk_check.csv",
              "rare_rows generating_mean threshold analytic fraction",values)
