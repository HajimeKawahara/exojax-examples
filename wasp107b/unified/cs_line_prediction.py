"""Calibrate the 64-direction maximum for the existing training planets."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binomtest

from band_shape import training
from line_distribution import simulate
from odds_table import supported
from pair_noise import NAME, U, clean, conditional, line_pairs, predict, read, stellar

COUNT = 1000000


def evaluate(obs,op,keys,c,basis,V,source,n):
    r = read(source,"reference")
    assert read(r["source"],"stats")["done"]
    edge = source.startswith("uCommon")
    with np.load(U/source/"draws.npz") as f:
        pi,y,lw = f["pi"][f["take"]],f["y"],f["lw"]
    if edge:
        old = read("uFocusedPair"+str(n)+"A",source)["results"]["Edge-means"]["lines"][NAME]
    else:
        lw = training(source,n,r,lw)
    partial = SimpleNamespace(bin_operator=op.bin_operator,T=np.empty((0,len(obs.data))))
    lp,pred = stellar(y,obs,partial,V,n)
    ll = lp[:,:,1]
    star = np.exp(ll-logsumexp(ll,axis=1,keepdims=True))
    values = pred.reshape(-1,8)
    records = {}
    for j,label in enumerate(r["labels"]):
        if not (label=="Edge-means" if edge else label.startswith("means/") or label=="CO/means"):
            continue
        m = lw[:,j].copy()
        prob = (np.exp(m[:,None])*star).ravel()
        np.testing.assert_allclose(prob.sum(),1.,rtol=0.,atol=1.e-8)
        mean = prob@values
        dev = values-mean
        spread = (dev.T*prob)@dev
        scale = np.sqrt(1.+np.diag(basis.T@spread@basis))
        score = (V@obs.data-mean)@basis/scale
        peak = np.argmax(abs(score))
        samples = simulate(507821+n+j,COUNT,values,prob,c)
        z = np.empty(COUNT)
        i = keys.index(NAME)
        below = 0
        for a in range(0,COUNT,25000):
            x = (samples[a:a+25000]-mean)@basis/scale
            z[a:a+len(x)] = abs(x).max(axis=1)
            below += np.count_nonzero(x[:,i]<=score[i])
        count = int((z>=abs(score[peak])).sum())
        ci = binomtest(count,COUNT).proportion_ci()
        q = 2.*min(below,COUNT-below)/COUNT
        tests = {}
        for t in sorted({i,peak}):
            delta = (V@obs.data-pred)@basis[:,t]
            a = predict(delta,star,m.copy(),pi,None)
            np.testing.assert_allclose(a["score"],score[t],atol=1.e-7,rtol=0.)
            if t==i:
                assert abs(q-a["p"])<6.*np.sqrt(2.*a["p"]/COUNT)
                if edge:
                    for k,v in old.items():
                        np.testing.assert_allclose(a[k],v,atol=1.e-7,rtol=1.e-7)
            a["valid"] = bool(all(supported([0.,u,v,h]) for u,v,h in (
                (a["mean_ess"],a["mean_peak"],a["mean_error"]),
                (a["ess"],a["peak"],a["error"]))))
            tests[keys[t]] = a
        records[label] = dict(peak=keys[peak],scores=score.tolist(),tests=tests,
            maximum=count/COUNT,interval=list(ci),simulated=q)
        print(source,n,label,keys[peak],count/COUNT,tests[NAME]["valid"],flush=True)
    assert len(records)==(3 if source.startswith("uInst") else 1)
    return records


def run(*sources):
    dest = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    names,V,c,*_ = clean(obs,op)
    keys,W = line_pairs(obs,names,V,c)
    V,c = V[:8],c[:8,:8]
    basis = np.linalg.solve(c,V@obs.cov@W.T)
    np.testing.assert_allclose(basis.T@V,W,atol=1.e-10)
    data = dict(keys=keys,count=COUNT,results={})
    for source in sources:
        a,b = [evaluate(obs,op,keys,c,basis,V,source,n) for n in (96,192)]
        for k in a:
            x,y = a[k],b[k]
            shift = np.max(abs(np.subtract(x["scores"],y["scores"])))
            match = x["peak"]==y["peak"]
            for field in y["tests"]:
                if field not in x["tests"]:
                    continue
                t,u = x["tests"][field],y["tests"][field]
                shift = max(shift,abs(np.log(t["p"]/u["p"])))
                match &= t["valid"] and u["valid"]
            y.update(delta=shift,usable=bool(match and shift<1.e-5))
        data["results"][source] = [a,b]
        dest.with_name("tails.json").write_text(json.dumps(data,allow_nan=False))
    dest.write_text(json.dumps(dict(summary="G395H detail from the means. Predict the largest of 64 standardized line scores under the training mixture. Check all orders, sampled tails and paired runs.")))


if __name__=="__main__":
    run(*sys.argv[1:])
