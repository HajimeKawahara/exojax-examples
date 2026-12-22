"""Keep sufficient statistics for the competing K-band responses in old CRIRES."""

import sys

import numpy as np
import pandas as pd

from crires_sites import C,E,SAMPLES,bank,coefficients,model
from exojax.utils.information import orthramp_gaussian

NAMES = """lab rate revised rev_lab c13_lab remove13 extra13 o17 o17_lab o18
linked remove network torch second far band far_move weak hitran ucl line_width
shift_line cool all_water weaken sharpen co_weak co_sharp column width pressure
spin blur no_ch4 switch strict restore minor old_minor joint far_joint no_h2s no_nh3""".split()


def responses(c):
    d = bank(c)
    for source,names in [("waterScale","weak hitran ucl cool all_water no_h2s no_nh3"),
                         ("condRevK","rate revised rev_lab c13_lab remove13 extra13 o17 o17_lab o18")]:
        z = np.load(f"data/{source}_{c}.npz")
        for k in ("grid","flux"):
            np.testing.assert_allclose(d[k],z[k],atol=1.e-10,rtol=0.)
        if source=="waterScale":
            d.update(line_width=z["width"],shift_line=z["position"])
        d.update({k:z[k] for k in names.split()})
    assert set(NAMES)<=d.keys()
    return {k:v for k,v in d.items() if k in NAMES+["grid","flux"] or k.startswith("blend_")}


def measure(d,t,cut):
    v = d["x"]-C*np.log(t)
    use = d["good"]&(abs(v)<=50.)&(d["tr"]>=cut)
    core = use&(abs(v)<=6.)
    n = int(use.sum())
    if n<12 or core.sum()<2:
        return
    y = d["pred"]
    base = np.column_stack([y,y*v/50.,d["shift"]])
    size = max(64,1<<(n-1).bit_length())
    w = d["white"](use)
    def pad(a):
        return np.pad(w(a),[(0,size-n),(0,0)][:a.ndim])
    g = np.column_stack([d["response"][k] for k in NAMES])
    z = orthramp_gaussian(pad(d["resid"]),pad(base),pad(g),np.ones(size),
                          gaussian_modes=pad(d["control"]))
    a = np.column_stack([z["normal_residual"],z["normal_responses"]])
    gram = a.T@a
    np.testing.assert_allclose(gram[0,1:],z["score"],atol=1.e-10)
    np.testing.assert_allclose(gram.diagonal()[1:],z["q"],atol=1.e-10)
    raw = np.column_stack([d["resid"],g])/(d["tr"].clip(.05)*d["contrast"])[:,None]
    return (dict(target=t,cut=cut,n=n,core=int(core.sum()),blue=int((v[use]<-12.).sum()),
                 red=int((v[use]>12.).sum())),gram[np.triu_indices(len(gram))],raw[core].mean(0))


if __name__=="__main__":
    name,source,calibration = sys.argv[1:]
    data = np.load(f"data/{source}.npz")
    log = pd.read_csv(E/(source+".csv"))
    cal = coefficients(pd.read_csv(E/(calibration+".csv")))
    stars = {c:responses(c) for c in "AB"}
    sky = dict(np.load("data/classicSky.npz"))
    rows,packed,cores = [],[],[]
    for visit,group in log[log.key.isin(cal.index)].groupby("visit"):
        for r in group.itertuples():
            targets = [t for t in SAMPLES if r.start<=t*np.exp((18.-r.bvc)/C)<=r.end]
            if not targets:
                continue
            c = cal.loc[r.key,"candidate"]
            d = model(data[r.key],stars[c],r,cal,sky,"native")
            for t in targets:
                for cut in (.85,.65):
                    result = measure(d,t,cut)
                    if result is None:
                        continue
                    status,stats,center = result
                    rows.append(dict(visit=visit,pair=r.pair,nod=r.nod,chip=r.chip,
                                     component=c,key=r.key,**status))
                    packed.append(stats)
                    cores.append(center)
        print(visit,len(rows),flush=True)
    pd.DataFrame(rows).to_csv(name+"_meta.csv",index=False)
    np.savez_compressed(name+"_normal.npz",labels=["residual",*NAMES],packed=packed,core=cores)
