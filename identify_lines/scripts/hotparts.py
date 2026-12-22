"""Extract hot NH3 and CH4 blocks with explicit checks on the discarded strength."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from water import strengths

DIR = Path("data/exomol")
LISTS = {"NH3":"14N-1H3__CoYuTe","CH4":"12C-1H4__MM"}
T = (900.,1300.,1800.)


def states(gas,path):
    columns = [0,1,2,3,4]+([17] if gas=="NH3" else [])
    d = pd.read_csv(str(path)+".states.bz2",sep=r"\s+",header=None,usecols=columns)
    expected, = [int(s.split()[0]) for s in Path(str(path)+".def").read_text().splitlines()
                 if "No. of states in" in s]
    np.testing.assert_equal(len(d),expected)
    np.testing.assert_array_equal(d[0],np.arange(1,expected+1))
    data = dict(e=d[1].values,g=d[2].values,j=d[3].values,unc=d[4].values)
    if gas=="NH3":
        data["k"] = d[17].values
    assert np.isfinite(d[[1,2,3]]).all().all()
    np.savez_compressed(gas+"_states.npz",**data)
    print(len(d),d[3].max(),d[4].isna().sum())


def extract(gas,path,b,mode="lines"):
    s = dict(np.load("data/"+gas+"_states.npz"))
    pf = np.loadtxt(str(path)+".pf",usecols=[0,1],unpack=True)
    file = str(path)+f"__{100*b:05d}-{100*b+100:05d}.trans.bz2"
    count = 0
    all_s = np.zeros(len(T))
    lost = all_s.copy()
    outside = all_s.copy()
    spill,lo,hi = 0,np.inf,-np.inf
    rows = []
    if mode!="lines":
        from weak import Bins
        bins = Bins(b,pf,{"CH4":17,"NH3":15}[gas])
    for d in pd.read_csv(file,sep=r"\s+",header=None,usecols=[0,1,2],chunksize=1000000):
        u,l = d[0].values-1,d[1].values-1
        assert min(u.min(),l.min())>=0 and max(u.max(),l.max())<len(s["e"])
        nu = s["e"][u]-s["e"][l]
        # The original block name need not contain every revised frequency.
        # Retain boundary crossings by state ID and audit their strength.
        assert nu.min()>0 and np.max(abs(s["j"][u]-s["j"][l]))<=1
        lo,hi = min(lo,nu.min()),max(hi,nu.max())
        cross = (nu<100*b)|(nu>=100*(b+1))
        spill += cross.sum()
        a = d[2].values
        y = np.array([strengths(t,a,s["g"][u],nu,s["e"][l],pf) for t in T])
        assert np.isfinite(y).all() and y.min()>=0.
        keep = y.max(axis=0)>=1.e-27
        all_s += y.sum(axis=1)
        outside += y[:,cross].sum(axis=1)
        lost += y[:,~keep].sum(axis=1)
        count += len(nu)
        if mode!="lines":
            lower = l[~keep]
            bins.add(nu[~keep],a[~keep],s["g"][u[~keep]],s["e"][lower],
                     s["j"][lower],dict(zip(T,y[:,~keep])))
        if mode=="weak":
            continue
        u,l = u[keep],l[keep]
        out = dict(u=u+1,l=l+1,A=a[keep],nu=nu[keep],el=s["e"][l],g=s["g"][u],
                   ju=s["j"][u],jl=s["j"][l],unc=np.hypot(s["unc"][u],s["unc"][l]))
        if gas=="NH3":
            out.update(ku=s["k"][u],kl=s["k"][l])
        rows.append(pd.DataFrame(out))
    tag = f"{gas}_{b}"
    if mode!="lines":
        bins.save(tag,T,lost)
    if mode=="weak":
        return
    d = pd.concat(rows,ignore_index=True)
    np.savez_compressed(tag+".npz",**{k:d[k].values for k in d})
    summary = pd.DataFrame(dict(temperature=T,lines=count,kept=len(d),strength=all_s,
                                omitted=lost,fraction=lost/all_s,low=lo,high=hi,
                                crossing=spill,crossing_fraction=outside/all_s))
    summary.to_csv(tag+"_cut.csv",index=False,float_format="%.10g")
    print(summary.to_string(index=False),flush=True)


if __name__=="__main__":
    gas,*blocks = sys.argv[1:]
    mode = blocks.pop(0) if blocks and blocks[0] in ("weak","both") else "lines"
    path = DIR/LISTS[gas]
    if not blocks:
        states(gas,path)
    for b in blocks:
        extract(gas,path,int(b),mode)
