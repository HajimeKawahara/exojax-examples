"""Measure proposal imbalance on the interrupted pilot. Retain no posterior draws."""
import json
import os
from pathlib import Path

import h5py
import numpy as np
from scipy.special import logsumexp

from evidence import LABELS
from forecast import ROOT
from trial import STORE,digest


def pilot():
    source = ROOT/"bayes1Uniform"
    key = (source/"ticket").read_text().split(".")[0]
    rec = STORE/"trials"/key
    end = json.loads((rec/"finish.json").read_text())
    assert end["input_check"]=="matched" and end["execution"]=="interrupted"
    assert end["start_sha256"]==digest(rec/"start.json")
    file = source/"sampling.h5"
    assert end["outputs"][str(file)]==digest(file)
    with h5py.File(file,"r") as f:
        s = f["sampler"]
        a = s.attrs
        assert a["explored"]
        n = a["shell_n"]
        cut = a["shell_end_exp"]
        v = np.repeat(a["shell_log_v"]-np.log(n),n)
        blobs = np.concatenate([s["blobs_"+str(i)][k:] for i,k in enumerate(cut)])
        terms = np.column_stack([blobs[k] for k in blobs.dtype.names[:len(LABELS)]])
        ll = np.concatenate([s["log_l_"+str(i)][k:] for i,k in enumerate(cut)])
        np.testing.assert_allclose(ll,logsumexp(terms,axis=1),atol=1.e-9)
        logw = v[:,None]+terms
        share = logsumexp(logw,axis=0)-logsumexp(v+ll)
        ess = np.exp(2.*logsumexp(logw,axis=0)-logsumexp(2.*logw,axis=0))
        calls = int(a["n_like"])
    shift = np.clip(np.round(share.max()-share),0.,10.)
    return dict(labels=LABELS,share=np.exp(share).tolist(),ess=ess.tolist(),proposal_shift=shift.tolist(),
                calls=calls,pilot_id=key,finish=digest(rec/"finish.json"))


if __name__=="__main__":
    result = pilot()
    print(result)
    out = Path(os.environ["MCEG_RESULT"])
    out.with_name("proposal.json").write_text(json.dumps(result,indent=2))
    out.write_text(json.dumps(dict(summary="Interrupted sampler pilot diagnosed. Use these constants only to rebalance the proposal. Estimate all integrals independently.",
             metrics={k:dict(value=v,unit="effective samples") for k,v in zip(LABELS,result["ess"])})))
