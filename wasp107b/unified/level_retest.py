"""Repeat the same two-instrument design on broader sets of possible planets."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from level_transfer import KEYS, records, test, read, U


def run(refs,*sources):
    out = Path(os.environ["MCEG_RESULT"])
    baseline = records(refs.split(","))
    rows,post = {},{}
    for src in sources:
        d = read(src,"transfer")
        with np.load(U/src/"cells.npz") as f:
            for k,r in d.items():
                assert k not in rows
                p = f[k]
                assert p.shape==(2,2,r["trials"][-1]["n"],2)
                rows[k],post[k] = p,r["trials"]
    doc = {}
    for tag,j in (("half",1),("most",2),("all",-1),("fixed",None)):
        take = {k:(v[j]["n"] if len(v)>1 else 0) if j is not None else
                (v[-1]["n"] if len(v)==1 else 0)for k,v in post.items()}
        if not sum(take.values()):
            continue
        data = {}
        for i,k in enumerate(KEYS):
            d,s,u = baseline[k]
            values = [u]+[rows[a][i,:,:n] for a,n in take.items() if n]
            data[k] = d,s,np.concatenate(values,axis=1)
        for rho in (0.,.05):
            for frac in (1.,.5):
                result = {key:test(data,KEYS,rho,frac,key=="outer",extend=True)for key in ("outer","inner")}
                label = f"{tag}/{rho}/{frac}"
                doc[label] = dict(take=take,**result)
                print(label,sum(take.values()),result["outer"].get("visits",result["outer"]["status"]),flush=True)
                out.with_name("plans.json").write_text(json.dumps(doc,default=lambda v:v.tolist(),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Refit counts and weights on the original planets plus each larger set of planets. The high-score target can move with the weights.")))


if __name__=="__main__":
    run(*sys.argv[1:])
