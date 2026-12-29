"""Precision of the fixed camera minus spectrograph step in a new experiment."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import norm

from repeat_levels import level, spectra, read, U
from level_transfer import load
from trial import digest

assert digest(U/"depot/methods/paired_precision/precision.py")=="6c0ac45385ed912b320e241d933a64240f233842bf01d148eeb31e43fbbea4a4"
from methods.paired_precision.precision import noise_limit

Z = norm.isf(.005)
BANDS = ("native","means","sing")


def precision(gap):
    if gap<=0.:
        return None
    sd = noise_limit([gap/2.],(.0001,1000.),threshold=Z,power=.8)
    d = gap/(sd*np.sqrt(2.))
    np.testing.assert_allclose(norm.sf(Z-d)+norm.sf(Z+d),.8,atol=1.e-12,rtol=0.)
    cover = gap/(np.sqrt(2.)*(Z+norm.ppf(.8)))
    np.testing.assert_allclose(norm.sf(Z-gap/(cover*np.sqrt(2.))),.8)
    assert cover<=sd+1.e-12
    return dict(point=sd,above=cover)


def run(refs,*jobs):
    dest = Path(os.environ["MCEG_RESULT"])
    stars = dict(np.load(U/"uIP/stellar.npz"))
    ref = read("uLevelRepeatExtended","levels")
    groups,base,y,old = zip(*spectra(refs.split(",")))
    assert dict(zip(base,groups))==ref["planets"] and len(base)==76
    weights,results,rows = {},{},[]
    labels = []
    with np.load(U/"uLevelRepeatExtended/weights.npz") as f:
        frozen = dict(f)
    for job in [None,*jobs]:
        if job is None:
            m,b = np.column_stack(y),np.column_stack(old)
            labels.extend(base)
        else:
            m,w,names,_ = load(job)
            assert w is None
            b = m
            labels.extend(job+"/"+k for k in names)
        terms = {t:level(t,stars,m,b,weights) for t in ("F444W",*BANDS)}
        for k,v in weights.items():
            np.testing.assert_allclose(v,frozen[k],atol=1.e-9,rtol=0.)
        cell = []
        for tag in BANDS:
            data,sd,pred = zip(terms["F444W"],terms[tag])
            h = ref["tests"][tag+"/3"]
            np.testing.assert_allclose(sum(data),h["data"],atol=1.e-7,rtol=0.)
            np.testing.assert_allclose(np.hypot(*sd),h["sd"],atol=1.e-7,rtol=0.)
            sample = np.add(*pred)
            if job is None:
                np.testing.assert_allclose(sample.max(0)[:2],[h["feasible"],h["upper"]],atol=1.e-7,rtol=0.)
            cell.append(sample[:,:3])
        rows.append(np.stack(cell))
        print(job,len(labels),flush=True)
    bank = np.concatenate(rows,axis=1)
    assert len(set(labels))==len(labels)==bank.shape[1]
    for tag,values in zip(BANDS,bank):
        obs = ref["tests"][tag+"/3"]["data"]
        control = values[:76,1].max()
        scale = precision(obs-control)["above"]*np.sqrt(2.)
        for n in (76,len(labels)):
            e = values[:n]
            test = dict(n=n,observed=obs)
            for i,name in enumerate(("feasible","upper","quiet")):
                j = np.argmax(e[:,i])
                high = e[j,i]
                gap = obs-high
                test[name] = dict(maximum=high,witness=labels[j],gap=gap,
                                  full=precision(gap),half=precision(.5*gap),
                                  old_cut_rate=norm.sf(Z+(control-high)/scale),
                                  old_sd_power=norm.sf(Z-gap/scale))
            results[tag+"/"+str(n)] = test
    dest.with_name("precision.json").write_text(json.dumps(results,allow_nan=False))
    dest.write_text(json.dumps(dict(summary=f"Required SD of each new band measurement. Fixed filter, independent errors and unknown star. Original 76 and {len(labels)} listed fits including repeats.")))


if __name__=="__main__":
    run(*sys.argv[1:])
