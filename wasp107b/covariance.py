"""Estimate and test a sparse plus shared covariance from the time scores."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky
from noise import chunks


def fit(s, col, length=20):
    # Pool lag estimates across columns. Only the adjacent lag is stable.
    err = np.linalg.norm(s, axis=1)
    z = s / err[:,None]
    good = np.diff(col)==1
    lag = np.mean((z[1:][good]*z[:-1][good]).sum(1))
    b = chunks(z, length)
    noise = (np.square(b).sum()/len(z)+2*lag*good.mean())/len(z)
    shared = max(0.,np.square(b.mean(0)).sum()-noise)
    return err, lag, shared


def correlation(col, lag, shared):
    diff = abs(col[:,None]-col)
    return (diff==0)*(1-shared) + (diff==1)*(lag-shared) + shared


def validation(s, col):
    # Alternate 40-integration spans. Predict held-out block sums and differences.
    out = []
    for side in (0,1):
        test = np.arange(s.shape[1])//40 % 2 == side
        train = s.copy()
        train[:,test] = 0
        e, lag, common = fit(train,col)
        hold = s-train
        # Correct for the unequal transit derivative leverage of the two halves.
        ratio = np.median(np.sum(hold**2, axis=1)/e**2)
        hold /= e[:,None]*np.sqrt(ratio)
        c = correlation(col,lag,common)
        rows = {}
        for length in (1,10,20,40):
            b = chunks(hold,length)
            scatter = []
            for n in (2,6,24,96):
                idx = np.arange(len(col)//n*n).reshape(-1,n)
                sub = c[idx[:,:,None],idx[:,None,:]]
                for signs in (np.ones(n),(-1.)**np.arange(n)):
                    expected = signs@sub@signs
                    actual = np.square(np.einsum("ijk,j->ik",b[idx],signs)).sum(1)
                    scatter.append(round(float(np.sqrt(np.mean(actual/expected))),5))
            rows[length] = scatter
        out.append(dict(held_out=side,variance_ratio=ratio,lag=lag,common=common,rms=rows))
    return out


def assemble(g,x,length=20):
    n = len(g["col"])
    c = np.zeros((n,n))
    summary = {}
    for j in (0,1):
        use = g["d"]==j
        col = g["col"][use]
        s = x["score"][use]
        err, lag, shared = fit(s,col,length)
        r = correlation(col,lag,shared)
        c[np.ix_(use,use)] = r * np.outer(err,err) * (1131/1128)
        summary["NRS"+str(j+1)] = dict(lag=lag, common=shared, validation=validation(s,col))
    answer = c + x["shared"] @ x["shared"].T
    cholesky(answer)
    return answer, summary


def model(data, variant="base"):
    # Propagate anomalies identified in the reduction without selecting on depth.
    e = np.sqrt(np.diag(data["cov"]))
    cov = data["cov"].copy()
    if variant=="diagonal":
        cov = np.diag(e**2)
    if variant=="formal":
        scale = np.maximum(1.,data["formal"]/e)
        cov *= np.outer(scale,scale)
    if variant=="broad":
        cov *= 1.10**2
    if variant=="narrow":
        cov *= .95**2
    if variant=="ld":
        cov += 3.*data["shared"]@data["shared"].T
    if variant=="correlated":
        for det in (False,True):
            loc = np.flatnonzero(data["d"]==det)
            dist = np.abs(np.subtract.outer(data["col"][loc],data["col"][loc]))
            cov[np.ix_(loc,loc)] += .03*np.outer(e[loc],e[loc])*np.exp(-dist/3.)
    if variant!="original":
        flagged = ~data["d"] & np.isin(data["col"],[231,373])
        flagged |= data["d"] & np.isin(data["col"],[92,1204])
        ids = np.flatnonzero(flagged)
        cov[ids,ids] += (4.*e[ids])**2
    return cov


def inputs():
    return dict(np.load("work/split/train.npz")) | dict(np.load("work/cov/noise.npz"))


if __name__ == "__main__":
    g = dict(np.load("work/split/train.npz"))
    x = dict(np.load("work/noise2/scores.npz"))
    dest = Path(sys.argv[1])
    cov, audit = assemble(g,x)
    np.savez_compressed(dest/"noise.npz",cov=cov,formal=x["formal"],shared=x["shared"])
    (dest/"checks.json").write_text(json.dumps(audit,indent=2)+"\n")
    for k,v in audit.items():
        print(k,v["lag"],v["common"])
        for h in v["validation"]:
            print(h["held_out"],h["variance_ratio"],h["rms"][20])
    Path(os.environ["MCEG_RESULT"]).write_text(json.dumps(dict(
        summary="Positive definite covariance with adjacent and shared modes. Next check predictive coverage.",
        metrics={k+"_lag1": dict(value=v["lag"],unit="correlation") for k,v in audit.items()})))
