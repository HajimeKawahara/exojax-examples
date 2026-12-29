"""Check the largest joint proposal weight at full ExoJAX resolution."""
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
from scipy.special import logsumexp, softmax

from marginal import Atmosphere, DELETED, LABELS, likelihood, prior
from shells import U, restore


def probe(job, engine, terms):
    info = json.loads((U/job/"stats.json").read_text())
    assert info["model"]=="gas" and info["labels"]+info["extra"]==LABELS+DELETED
    with tempfile.TemporaryDirectory() as t:
        run = restore(job,info,t)
    sampler = run.sampler
    u,w,lp,blobs = sampler.posterior(return_blobs=True)
    np.testing.assert_allclose(np.exp(-logsumexp(2*w)),info["n_eff"],rtol=1.e-9)
    row = w.argmax()
    shell = np.searchsorted(sampler.shell_n.cumsum(),row,side="right")
    joint = np.asarray(blobs[row].tolist())+info["shifts"]
    k = joint.argmax()
    name = (LABELS+DELETED)[k]
    col = blobs[blobs.dtype.names[k]]
    best = col.argmax()
    assert np.isclose(lp[row],logsumexp(joint),rtol=0.,atol=1.e-8)
    p = np.array([prior(x,"gas") for x in u[[row,best]]])
    ref = np.stack([np.asarray(terms(engine(x))) for x in p])
    delta = ref[:,k]-col[[row,best]]
    lv = w[[row,best]]-lp[[row,best]]
    return dict(row=int(row),shell=int(shell),draws=int(sampler.shell_n[shell]),
                peak=float(np.exp(w[row])),column=name,fraction=float(softmax(joint)[k]),
                weights=np.exp(run.estimate.log_weights[row]).tolist(),
                best=int(best),log_volume_gap=float(lv[0]-lv[1]),
                guide_gap=float(col[row]-col[best]),reference_minus_guide=delta.tolist(),
                parameters=p.tolist())


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    engine,terms = Atmosphere(limit=1),likelihood(96,windows=True)
    peaks = {j:probe(j,engine,terms) for j in sys.argv[1:]}
    out.with_name("peaks.json").write_text(json.dumps(peaks,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Peak and best guide likelihood rows on the reference grid. No evidence estimates.")))
