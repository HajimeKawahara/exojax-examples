"""Test relative peak heights in the 3000 K emission list of Zobov et al."""

from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from catalog import BASE, partition, states, strengths

PEAKS = {42:[4265.37915,4269.75526],46:[4657.00817,4657.14908]}
HOT = [395461,519671,320534]


def observed(b):
    # A blend can occur on multiple rows at identical height.
    a = []
    for row in Path("data/S0022285206000646-mmc1.txt").read_text().splitlines():
        x,_,y,label = re.fullmatch(r"\s*([\d.]+)\((\d+)\)\s*([.\d]+)\s*(.*)",row).groups()
        if b*100+2<float(x)<(b+1)*100-2:
            a.append((float(x),float(y),bool(label) and label[0].isdigit()))
    d = pd.DataFrame(a,columns=["peak","height","water"])
    a = d.groupby("peak")
    assert (a.height.nunique()==1).all()
    f = a.agg(height=("height","first"),water=("water","all"),labels=("water","sum"))
    f["distance"] = np.min(abs(f.index.to_numpy()[:,None]-PEAKS[b]),axis=1)
    assert (f.distance==0).sum()==2
    return f[f.water|(f.distance<.3)].reset_index()


def catalogue(b):
    # The cooler stellar selection can discard appreciable torch emission.
    z = states()
    e,g = z["pok"],z["g"]
    file = f"{BASE}__{100*b:05d}-{100*b+100:05d}.trans.bz2"
    frames = []
    for a in pd.read_csv(file,sep=r"\s+",names=["u","l","A"],chunksize=500000):
        u,l = a.u.values,a.l.values
        w = e[u]-e[l]
        s = strengths(3300.,a.A.values,g[u],w,e[l],partition(BASE))
        frames.append(a[s>1.e-27])
    d = pd.concat(frames,ignore_index=True)
    u,l = d.u.values,d.l.values
    d["nu"] = e[u]-e[l]
    error = np.hypot(z["werr"][u],z["werr"][l])
    update = (np.minimum(z["nlab"][u],z["nlab"][l])>=2)&(error<.01)
    d["reference"] = np.where(update,z["w24"][u]-z["w24"][l],d.nu)
    d["el"] = e[l]
    d["g"] = g[u]
    d["s3000"] = strengths(3000.,d.A.values,g[u],d.nu.values,e[l],partition(BASE))
    return d


def test(b,obs,d):
    variants = ["original","network","weak","double","no_pair"] if b==42 else [
        "original","network","no_third","shift_third","double","double_all"]
    for name in variants:
        x = d.nu.copy() if name=="original" else d.reference.copy()
        local = abs(d.nu-4657.067415)<.1554
        third = local&(d.u==320534)
        scale = np.ones(len(d))
        if name=="no_third":
            scale[third] = 0.
        if name=="no_pair":
            scale[d.u.isin([376904,363984])&(abs(d.nu-4265.38)<.1)] = 0.
        if name=="shift_third":
            x[third] = 4657.00817
        if name=="double_all":
            scale[local] = 2.
        if name=="double":
            scale[local&d.u.isin(HOT) if b==46 else (d.u==137511)&(d.l==112185)] = 2.
        if name=="weak":
            scale[(d.u==137511)&(d.l==112185)] = .923585
        ix = np.argsort(x.to_numpy())
        nu = x.to_numpy()[ix]
        select = obs.index[(obs.distance<.3)|(obs.water&(obs.distance>1.))]
        groups = [(i,slice(*np.searchsorted(nu,obs.at[i,"peak"]+np.array([-.4,.4])))) for i in select]
        for t in [2700.,3000.,3300.]:
            # Optically thin LTE power in each line, up to a common scale.
            w = (scale*d.A*d.g*x*np.exp(-1.438776877*(x+d.el)/t)).to_numpy()[ix]
            for width in [.02,.03,.04]:
                step = np.arange(-.05,.0501,.002)
                rows = []
                for i,sl in groups:
                    delta = nu[sl]-obs.at[i,"peak"]
                    y = np.exp(-.5*((step[:,None]-delta)/width)**2)@w[sl]
                    k = np.argmax(y)
                    rows.append(dict(i=i,at_peak=y[len(step)//2],maximum=y[k],shift=step[k]))
                a = obs.join(pd.DataFrame(rows).set_index("i"),how="inner")
                good = a.water&(a.distance>1.)&(abs(a["shift"])<=.02)&(a.height>0.)
                assert good.sum()>=25
                ratio = (a.height/a.at_peak)[good]
                for r in a[a.distance<.3].itertuples():
                    yield dict(variant=name,temp=t,sigma=width,nu=r.peak,height=r.height,
                               labels=r.labels,controls=good.sum(),expected=r.at_peak*ratio.median(),
                               offset=r.shift,maximum=r.maximum*ratio.median(),
                               lo=r.at_peak*ratio.quantile(.16),hi=r.at_peak*ratio.quantile(.84))


if __name__=="__main__":
    block = int(sys.argv[1])
    obs,lines = observed(block),catalogue(block)
    nearby = np.min(abs(lines.nu.to_numpy()[:,None]-PEAKS[block]),axis=1)<.25
    a = lines[nearby&(lines.s3000>1.e-24)].sort_values("nu")
    a.to_csv(f"torch{block}_lines.csv",index=False,float_format="%.12g")
    out = pd.DataFrame(test(block,obs,lines))
    out.to_csv(f"torch{block}_peaks.csv",index=False,float_format="%.10g")
    print(len(obs),len(lines),len(a),len(out))
