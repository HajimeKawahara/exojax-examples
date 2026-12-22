"""Associate assigned HITRAN2024 methane lines with the hot MM transitions."""

import sys

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from catalog import partition,strengths
from hitran_lines import DTYPE,records,strength

PATH = "data/hitran/CH4.par"
BASE = "data/exomol/12C-1H4__MM"


def hitran():
    a = records(np.fromfile(PATH,dtype=DTYPE))
    with open(PATH) as f:
        labels = [(r[97:102],r[112:117],r[127:129],r[146:153]) for r in f]
    d = pd.DataFrame(labels,columns=["ju","jl","accuracy","g"]).apply(pd.to_numeric,errors="coerce")
    assert len(d)==len(a)
    a = a.join(d)
    a["S"] = strength(a,1300.)
    return a


def pair(h,d,shift):
    # Require agreement in J on both ends and upper statistical weight.
    def key(x,nu,el):
        return np.column_stack([nu/.15,el/.03,2*x.jl,2*x.ju,2*x.g])
    tree = cKDTree(key(d,d.nu,d.el))
    ids = tree.query_ball_point(key(h,h.wav+shift,h.El),1.,p=np.inf)
    i = np.flatnonzero([len(v)==1 for v in ids])
    j = np.array([ids[k][0] for k in i],dtype=int)
    ok = np.bincount(j)[j]==1
    a,b = h.iloc[i[ok]],d.iloc[j[ok]]
    out = b.copy()
    out["hit"] = a.wav.values
    out["hit_A"] = a.A.values
    out["hit_El"] = a.El.values
    out["hit_S"] = a.S.values/.9882741
    out["accuracy"] = a.accuracy.values
    out["ratio"] = out.hit_A/out.A
    out["delta"] = out.hit-out.nu
    return out


def select(block,h):
    lo,hi = 100*block,100*(block+1)
    b = h[h.wav.between(lo,hi)]
    a = b[(b.iso==1)&(b.A>0.)&(b.g>0.)].dropna(subset=["jl","ju"])
    with np.load(f"data/CH4_{block}.npz") as z:
        # Work only with states close enough to a lower HITRAN level.
        x = np.sort(a.El.unique())
        el = z["el"]
        use = np.searchsorted(x,el+.031)>np.searchsorted(x,el-.031)
        d = pd.DataFrame({k:z[k][use] for k in z})
    d["S"] = strengths(1300.,d.A.values,d.g.values,d.nu.values,d.el.values,partition(BASE))
    d = d[d.S>=1.e-26]
    controls = []
    for shift in (0.,-.8,.8,-2.,2.,-5.,5.):
        z = pair(a,d,shift)
        consistent = z[z.ratio.between(.5,2.)]
        controls.append(dict(block=block,shift=shift,assigned=len(a),hot=len(d),unique=len(z),
                             consistent=len(consistent),power=consistent.S.sum()))
        if shift==0.:
            out = z.assign(block=block)
            out["tight"] = (abs(out.delta)<.025)&(abs(out.hit_El-out.el)<.005)&out.ratio.between(.5,2.)
    print(block,len(a),len(d),len(out),out.tight.sum(),flush=True)
    return out,pd.DataFrame(controls)


if __name__=="__main__":
    name,*blocks = sys.argv[1:]
    a = hitran()
    pairs,controls = zip(*(select(int(k),a) for k in blocks))
    df = pd.concat(pairs)
    assert not df.duplicated(["u","l"]).any()
    np.savez_compressed(name+".npz",**{k:v.values for k,v in df.items()})
    pd.concat(controls).to_csv(name+".csv",index=False,float_format="%.9g")
