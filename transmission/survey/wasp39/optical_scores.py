"""Re-evaluate the same atmospheric draws under alternate G395H responses."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from detail import Detail
from measure import CASES
from noise import Noise
from posterior import draws, MODELS
from run import WORK, digest
from score import table
from sensitivity import compare, diagnostics, opened


def read_curves(file, shape):
    # Preserve the two locked trials. NumPy 2 wrote a scalar repr in the last dimension.
    a,b,n = shape
    old = f"{{'descr': '<f4', 'fortran_order': False, 'shape': ({a}, {b}, np.int64({n})), }}"
    with file.open("rb") as stream:
        header = stream.read(128)
    if header[:10]==b"\x93NUMPY\x01\x00v\x00" and header[10:].strip()==old.encode():
        assert file.stat().st_size==128+4*a*b*n
        return np.memmap(file,dtype="<f4",mode="r",offset=128,shape=shape)
    values = np.load(file,mmap_mode="r")
    assert values.shape==shape
    return values


def calibration(out,names,alternate,central,base,run):
    """Compare full-model response choices at fixed data and atmospheric prior."""
    ref = diagnostics(central[:,None],base,run)
    shift = alternate["z"]-ref["z"]
    repeats = alternate["rep"]-ref["rep"]
    span = np.ptp(repeats[:,:,3:]-repeats[:,:,:3],axis=0)
    rows = []
    for i,name in enumerate(names):
        for j,case in enumerate(CASES):
            ids = [j,j+3]
            b,n = shift[i,ids]
            ess = min(alternate["ess"][i,ids].min(),ref["ess"][0,ids].min())
            peak = max(alternate["peak"][i,ids].max(),ref["peak"][0,ids].max())
            rows.append((name,case,b,n,n-b,ess,peak,span[i,j]))
    table(out,"calibration.csv","variant case delta_lnZ_B delta_lnZ_N conditional min_ess peak replicate_span",rows)


def main(sources):
    out = Path(os.environ["W39_JOB"])
    _,t = opened()
    d = Detail(t)
    y = d(t["yG"])
    coarse = Noise(t,"G",t["B"])
    fine = Noise(t,"G")
    results = {}
    books = [json.loads((WORK/j/"replay.json").read_text()) for j in sources]
    for model in (m for m in MODELS if m in books[0]):
        jobs = [j for j,b in zip(sources,books) if model in b][-2:]
        assert len(jobs)==2
        p,base,pred,ll,run = draws(jobs,model)
        extra = ll-ll[:,0:1]
        variants,parts = [],[]
        for job in jobs:
            record = json.loads((WORK/job/"replay.json").read_text())[model]
            entries = record.get("parts",[job])
            assert sum(json.loads((WORK/s/"replay.json").read_text())[model]["n"] for s in entries)==record["n"]
            parts.extend(entries)
        offset = 0
        for job in parts:
            book = json.loads((WORK/job/"replay.json").read_text())[model]
            file = WORK/job/f"{model}-optics.npy"
            assert digest(file)==book["optics"]
            curves = read_curves(file,(len(book["options"]),book["n"],len(t["yG"])))
            if not variants:
                names = book["options"]
            assert names==book["options"]
            alt = []
            for g in curves:
                rows = []
                for k in range(0,len(g),512):
                    r = g[k:k+512]-t["yG"]
                    rows.append(-.5*np.column_stack([coarse(r)[0],fine(r)[0]]))
                b,n = np.vstack(rows).T
                aux = extra[offset:offset+book["n"]]
                alt.append(np.column_stack([b[:,None]+aux,n[:,None]+aux]))
            variants.append(np.stack(alt,axis=1))
            offset += book["n"]
        assert offset==len(p)
        alt = np.concatenate(variants)
        # A discrete sensitivity prior shared by both samplings and gas hypotheses.
        gain = d.log_update(t["yG"],pred[:,:len(y)])-.5*(y@y)
        central = np.column_stack((ll,ll+gain[:,None]))
        terms = [alt[:,names.index("rvBlue")],central,alt[:,names.index("rvStar")]]
        mixed = logsumexp(np.stack(terms,axis=-1),b=[.25,.5,.25],axis=-1)
        names = [*names,"rvMixture"]
        results[model] = diagnostics(np.concatenate((alt,mixed[:,None]),axis=1),base,run)
        if model=="all":
            calibration(out,names,results[model],central,base,run)
        print(model,len(p),flush=True)
    compare(out,names,results,"optics.csv")


if __name__ == "__main__":
    main(sys.argv[1:])
