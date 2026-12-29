"""Compare fixed design scores to the spent measurements."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from orthramp import factorize

from detail import conditional
from hulls import support
from passbands import U
from repeat import view
from response_power import read, VARIANTS


def check(src,job,gas):
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    _,v,x = view("native","Transfer-full")
    np.testing.assert_array_equal(obs.cov,v.cov)
    np.testing.assert_array_equal(obs.data,v.data)
    saved = dict(np.load(U/job/"weights.npz"))
    raw = dict(np.load(U/src/"forecasts.npz"))
    if gas=="CO":
        ref = read(job,"plans")
        saved = {"all_"+k:w for k,w in saved.items()}
        split = read(src,"gaps")["split"]
        curves,raw = raw,dict(np.load(U/"uWeakShift/forecasts.npz"))
    else:
        ref = read(job,"repeats")["all"]
    h = saved["all_native"]
    c,t = obs.cov,op.T
    low = op.bins.T@(op.gain.T@h)
    detail = t@c@h
    extra = t.T@detail
    np.testing.assert_allclose(low+extra,h,atol=1.e-12,rtol=0.)
    np.testing.assert_allclose([low@c@low+extra@c@extra,h@c@h],[1.,1.],atol=1.e-8)
    remove = factorize(t@x,noise_std=np.ones(op.rank))
    clean = t.T@np.asarray(remove.adjoint(remove.apply(detail)))
    for z in (extra,clean):
        np.testing.assert_allclose(op.bins@c@z,0.,atol=1.e-7)
    designs = dict(native=h,means=op.bins.T@saved["all_means"],
                   retained=low,extra=extra,clean=clean)
    result = {}
    for label,z in designs.items():
        sd = np.sqrt(z@c@z)
        if label in ref or label=="clean":
            np.testing.assert_allclose(z@x,0.,atol=1.e-7)
        w = z/sd
        value = w@obs.data
        ranges = []
        for key in VARIANTS:
            vertices = np.c_[np.ones(len(w)),1.+.05*(raw[key][obs.mask]-1.)]
            if gas=="CO":
                models = np.split(curves[key][obs.mask].T,[split])
            else:
                a,b,k = np.split(raw[key+"_"+gas][:,obs.mask],3)
                models = (np.vstack((a,b)),k) if gas=="CH4" else (a,b)
            def bounds(bank):
                hi,lo = [max(support(sign*w*m,vertices,vertices).upper for m in bank)
                         for sign in (1.,-1.)]
                return [-lo,hi]
            ranges.append([bounds(bank) for bank in models])
        boxes = np.array(ranges)
        all_cases = np.c_[boxes[:,:,0].min(0),boxes[:,:,1].max(0)]
        if label in ref:
            np.testing.assert_allclose([sd,all_cases[0,0],all_cases[1,1]],
              [1.,ref[label]["min_A"],ref[label]["max_B"]],rtol=0.,atol=1.e-6)
        result[label] = dict(sd=float(sd),observed=float(value),continuum=(w@x).tolist(),
                             base=boxes[0].tolist(),all=all_cases.tolist(),
                             residual=(value-all_cases[:,::-1]).tolist())
        print(label,round(sd,4),round(value,4),np.round(value-all_cases[:,::-1],4).tolist(),flush=True)
    np.testing.assert_allclose(result["native"]["observed"],
           sum(result[k]["observed"]*result[k]["sd"] for k in ("retained","extra")),atol=1.e-7)
    out.with_name("directions.json").write_text(json.dumps(dict(gas=gas,tests=result)))
    out.write_text(json.dumps(dict(summary="Forecast errors on spent spectra for "+gas+
                      ". Bounds allow all nine responses and varying stellar surfaces.")))


if __name__=="__main__":
    check(*sys.argv[1:])
