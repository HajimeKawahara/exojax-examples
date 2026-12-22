"""Keep only the requested line tests and the central samples for inspection."""

import sys

import numpy as np
import pandas as pd

from rr_science import test


if __name__=="__main__":
    name,model,index,targets,*tags = sys.argv[1:]
    sites = list(map(float,targets.split(",")))
    labels = [k for k in np.load(f"data/{model}_A.npz") if k!="grid" and
              not k.startswith(("water","blend_"))]
    assert labels[0]=="flux"
    def score(d,key,t,names):
        if t not in sites:
            return pd.DataFrame(),[]
        samples,rows = test(d,key,t,names)
        keep = [a for a in rows if a["cut"]<=.85 and a.get("scale",1.)==1.]
        return samples.loc[abs(samples.v)<=16.],keep
    if name.startswith("eso"):
        from eso_science import run
        run(name,model,list(map(int,index.split(","))),[60000,0],tags==["std"],score)
    else:
        from rr_heads import run
        run(name,model,int(index),labels,["direct","sites="+targets,*tags],score)
