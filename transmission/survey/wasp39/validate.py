"""Check the mixed precision solver against the full ExoJAX calculation."""
import json
import os
from pathlib import Path
import sys
import time

import jax
import numpy as np

from model import START, HIGH, LOW, load_band


def check(band, optics):
    predict, _, args = load_band(band, optics, verify=True)
    points = np.array([LOW, HIGH, START, *np.random.default_rng(410).uniform(LOW,HIGH,(8,len(LOW)))])
    f = jax.jit(predict, static_argnums=2)
    ref = np.stack([np.array(f(p,args,True)) for p in points])
    fast = np.stack([np.array(f(p,args,False)) for p in points])
    err = np.abs(ref-fast)
    start = time.monotonic()
    for p in np.tile(points,(10,1)):
        f(p,args,False).block_until_ready()
    report = dict(max_error=float(err.max()), rms_error=float(np.mean(err**2)**.5),
                  ms=(time.monotonic()-start)*100/len(points),
                  start_range=[float(ref[2].min()),float(ref[2].max())])
    print(report)
    assert np.isfinite(err).all() and err.max() < .02
    (Path(os.environ["W39_JOB"])/"check.json").write_text(json.dumps(report,indent=2))


if __name__ == "__main__":
    check(*sys.argv[1:])
