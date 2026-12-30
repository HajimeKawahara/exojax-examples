"""Replace the proposal spectrum on every retained draw by a full-grid calculation."""
import json
import os
from pathlib import Path
import sys
import time

import jax
import numpy as np
from methods.shared_evidence.integrals import summarize

from likelihood import Binned, training
from model import load_band, MODELS
from optics import CASES, operators, with_variants
from run import digest, WORK


def replay(narrow, wide, *models):
    out = Path(os.environ["W39_JOB"])
    start = time.monotonic()
    t = training()
    score = Binned(t)
    roots = [WORK/narrow, WORK/wide]
    info = [json.loads((r/"sampling.json").read_text()) for r in roots]
    summary, groups, checksums = {}, {}, {}
    for model in models or MODELS:
        samples = [r/f"{model}.npz" for r in roots]
        for block, f, s in zip(("narrow","wide"), samples, info):
            assert digest(f) == s[model]["sha256"] and s[model]["block"] == block
        a,b = (dict(np.load(f)) for f in samples)
        p = np.vstack((a["p"],b["p"]))
        cut, n = len(a["p"]), len(p)
        # Never credit the same prior volume to two proposal blocks.
        base = np.full((n,3),-np.inf)
        base[:cut,0] = a["log_base"]
        base[cut:,1:] = b["log_base"][:,None]
        groups[model] = (p,base,np.empty((n,sum(len(t["w"+b]) for b in "GSM")),np.float32))

    # Reuse GPU memory between bands. Keep a prediction for every proposal point.
    edges = np.cumsum([0]+[len(t["w"+b]) for b in "GSM"])
    for band, lo, hi in zip("GSM",edges,edges[1:]):
        forward, high, data = load_band(band,"opt"+band+"2",verify=True)
        predict = with_variants(high) if band=="G" else jax.jit(forward)
        args = (data,tuple(operators())) if band=="G" else (data,)
        for model,(p,_,pred) in groups.items():
            print(band,model,len(p),round(time.monotonic()-start,1),flush=True)
            if band=="G":
                target = out/f"{model}-optics.npy"
                variants = np.lib.format.open_memmap(target,mode="w+",dtype=np.float32,
                                                     shape=(len(CASES),len(p),int(hi-lo)))
            for i in range(0,len(p),32):
                queue = [predict(param,*args) for param in p[i:i+32]]
                values = np.stack([np.asarray(y) for y in queue])
                if band=="G":
                    variants[:,i:i+len(queue)] = values[:,1:].swapaxes(0,1)
                    values = values[:,0]
                pred[i:i+len(queue),lo:hi] = values
            if band=="G":
                variants.flush()
                del variants
                checksums[model] = digest(target)
        del data, args, predict, forward, high
    for model,(p,base,pred) in groups.items():
        n = len(p)
        ll = np.stack([score(np.split(row,edges[1:3])) for row in pred])
        est = summarize(base+ll)
        assert np.isfinite(est.log_z).all()
        file = out/f"{model}.npz"
        np.savez(file,p=p,log_base=base,pred=pred,ll=ll)
        z = info[0][model]["z"] + info[1][model]["z"]
        summary[model] = dict(z=est.log_z.tolist(),ess=est.ess.tolist(),peak=est.peak.tolist(),
                              n=n,sha256=digest(file),proposal=[narrow,wide],
                              correction=(est.log_z-z).tolist(),optics=checksums[model],
                              options=list(CASES))
        print("Done",model,np.round(est.log_z,3),np.round(est.ess),
              np.round(est.peak,4),round(time.monotonic()-start,1),flush=True)
        (out/"replay.json").write_text(json.dumps(summary,indent=2))


if __name__ == "__main__":
    replay(*sys.argv[1:])
