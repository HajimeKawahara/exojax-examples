"""Keep BT2 opacity near Table 4 even when rotational assignments are missing."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from catalog import BASE,partition,strengths


def levels():
    d = pd.read_csv("data/1H2-16O__BT2.states.bz2",sep=r"\s+",header=None,index_col=0,
                    usecols=[0,1,2,3,10,11,12,13,14],na_values="*")
    assert d.index.equals(pd.RangeIndex(1,len(d)+1))
    return d


if __name__=="__main__":
    name,block = sys.argv[1:]
    d = levels()
    e,g = [np.r_[0.,d[i]] for i in (1,2)]
    sites = np.sort(1.e4/np.unique(np.r_[pd.read_csv("table4.csv").rest_um,1.62640]))
    f, = Path("data").glob(f"*BT2__{block}-*.trans.bz2")
    parts = []
    total = near = 0
    for a in pd.read_csv(f,sep=r"\s+",names=["u","l","A"],chunksize=500000):
        total += len(a)
        nu = e[a.u]-e[a.l]
        keep = np.searchsorted(sites,nu+5.)>np.searchsorted(sites,nu-5.)
        near += keep.sum()
        if keep.any():
            b = a[keep]
            s = strengths(1800.,b.A.values,g[b.u],nu[keep],e[b.l],partition(BASE))
            parts.append(b[s>=1.e-27])
    lines = pd.concat(parts)
    print(block,total,near,len(lines),flush=True)
    np.savez_compressed(name+".npz",u=lines.u.to_numpy("i4"),l=lines.l.to_numpy("i4"),A=lines.A)
