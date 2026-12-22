"""Check elemental budgets and hot line strengths before fitting the spectra."""

import bz2
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

from check_atlas import C
from exojax.utils.zsol import AAG21
from water import strengths

TEMPS = (1000,1500,2000)
LOW,HIGH = 4050.,6800.
COLUMN = 1.e6/(1.e5*2.3*1.66054e-24)  # gas particles per cm2 per bar


def budget(name,chem):
    formula = {}
    for a,n in re.findall("([A-Z][a-z]?)([0-9]*)",name):
        formula[a] = formula.get(a,0)+int(n or 1)
    limits = [1.]
    for a,n in formula.items():
        z = AAG21[a][0]
        if not np.isfinite(z) or a=="Li":
            z = AAG21[a][2]+AAG21["Si"][0]-AAG21["Si"][2]
        limits.append(3.4*10.**(z-12)/n)
    if len(formula)==1 and next(iter(formula.values()))==1:
        key = next(iter(formula))
    else:
        key = "".join(a+str(formula[a]) for a in sorted(formula))
    if name.endswith("+"):
        key += "+"
    if name=="HCN":
        key = "C1H1N1_1"
    if key not in chem:
        return min(limits),np.nan,np.nan,np.nan
    cols = chem[chem.bar.between(.03,10.)].groupby("mode")[key].max()
    return min(limits),cols.gas,cols.equilibrium,cols.rainout


def exomolhr(folder):
    columns = ["nu","S","unc","A",'E"',"g'","J'",'J"']
    meta = json.load(open("data/exomolhr.all.json"))["molecules"]
    for path in sorted(Path(folder).glob("*.parquet")):
        name,iso,source = path.stem.split("__")
        assert any(z["iso_slug"]==iso and z["dataset_name"]==source for z in meta[name]["linelist"])
        lines = pd.read_parquet(path,columns=columns,filters=[("nu",">=",LOW),("nu","<=",HIGH)])
        lines.columns = ["nu","reference","unc","A","el","g","ju","jl"]
        yield name,iso,source,lines,path.with_name(iso+"__"+source+".pf")


def full():
    meta = json.load(open("data/exomol.all.json"))["molecules"]
    keys = {x["iso_slug"]+"__"+x["dataset_name"]:k for k,v in meta.items() for x in v["linelist"]}
    for path in sorted(Path("data/exomol").glob("*.trans.bz2")):
        iso,source,*part = path.name.split(".trans")[0].split("__")
        tag = iso+"__"+source
        levels = np.loadtxt(path.with_name(tag+".states.bz2"),usecols=(0,1,2,3))
        j = levels[:,0].astype(int)
        state = np.full((j.max()+1,3),np.nan)
        state[j] = levels[:,1:]
        with bz2.open(path,"rt") as f:
            ncol = len(next(f).split())
        cols = ["u","l","A","nu"][:ncol]
        chunks = []
        total = 0
        low,high = np.inf,-np.inf
        for d in pd.read_csv(path,header=None,sep=r"\s+",usecols=range(len(cols)),names=cols,
                             chunksize=500000):
            total += len(d)
            diff = state[d.u,0]-state[d.l,0]
            assert np.isfinite(diff).all()
            if "nu" not in d:
                d["nu"] = diff
            d["offset"] = d.nu-diff
            low,high = min(low,d.nu.min(),diff.min()),max(high,d.nu.max(),diff.max())
            chunks.append(d[d.nu.between(LOW,HIGH)].copy())
        lines = pd.concat(chunks,ignore_index=True)
        lines["el"],lines["jl"] = state[lines.l,0],state[lines.l,2]
        lines["g"],lines["ju"] = state[lines.u,1],state[lines.u,2]
        print(tag,part,len(j),total,len(lines),low,high,flush=True)
        yield keys[tag],iso,"_".join([source,*part]),lines,path.with_name(tag+".pf")


def molecules(folder):
    for name,iso,source,d,p in (full() if folder=="full" else exomolhr(folder)):
        mass = sum(int(m)*int(n or 1) for m,n in re.findall(r"(\d+)[A-Z][a-z]?(\d*)",iso))
        pf = np.loadtxt(p,usecols=[0,1],unpack=True)
        # The intermediate Q(296) cancels in strengths(). CH starts at 1000 K.
        temps = (296,*TEMPS) if "reference" in d else TEMPS
        if len(d):
            assert pf[0,0]<=min(temps) and pf[0,-1]>=max(temps)
        for t in temps:
            d[f"S{t}"] = strengths(t,d.A.values,d.g.values,d.nu.values,d.el.values,pf)
        yield name,iso,source,mass,d


def atomic():
    for path in sorted(Path("data").glob("atom*.npz")):
        for k,d in pd.DataFrame(dict(np.load(path))).groupby("species"):
            yield k.split("_")[0],"atom",d.source.iloc[0],d.mass.iloc[0],d.rename(columns={"delta":"offset"})


def inventory(prefix,streams):
    chem = pd.read_csv("mceg/evidence/gas_abundances.csv")
    targets = pd.read_csv("mceg/evidence/open.csv").target
    totals,near,store = [],[],{}
    for name,iso,source,mass,d in streams:
        key = dict(gas=name,iso=iso,source=source)
        cap,gas,eq,rain = budget(name,chem)
        d = d.sort_values("nu")
        if "reference" in d:
            check = d[(d.reference>1.e-55)&(d.S296>1.e-55)]
            ratios = check.S296/check.reference
        else:
            ratios = pd.Series(dtype=float)
        strengths = d[[f"S{t}" for t in TEMPS]].to_numpy()
        assert np.isfinite(strengths).all() and (strengths>=0).all()
        # Sum optically thin equivalent widths in velocity units. The test uses
        # a 10 km/s bin, ten bars and the entire limiting elemental inventory.
        eqv = strengths*(C*COLUMN/d.nu.to_numpy())[:,None]
        bound = eqv.max(axis=1)*cap
        total = dict(**key,mass=mass,n=len(d),cap=cap,gas_only=gas,equilibrium=eq,
            rainout=rain,ratio296=ratios.median(),max_error296=(ratios-1).abs().max(),
            max_offset=d.offset.abs().max() if "offset" in d else np.nan,peak=bound.max(initial=0))
        totals.append(total)
        for t in targets:
            nu = 1.e4/t
            l,r = np.searchsorted(d.nu,nu*np.exp(np.array([-65.,65.])/C))
            v = C*np.log(nu/d.nu.values[l:r])
            y = eqv[l:r]
            core = y[abs(v)<25]
            row = dict(**key,target=t,near=r-l,core=len(core),
                       extreme=core.sum(axis=0).max()*cap,chemistry=core.sum(axis=0).max()*rain,
                       **{f"W{temp}":w for temp,w in zip(TEMPS,core.sum(axis=0))})
            if r>l:
                idx = int(np.argmax(y[:,1]))
                z = d.iloc[idx+l]
                row.update(v=v[idx],**{k:z[k] for k in ["nu","unc","el","jl","ju","u","l","S1500"] if k in z})
            near.append(row)
        if len(d) and bound.sum()>1.e-5:
            store[str(len(totals)-1)] = np.column_stack([d.nu,strengths])
        print(name,iso,len(d),total["peak"],total["ratio296"],flush=True)
    pd.DataFrame(totals).to_csv(prefix+"_counts.csv",index=False,float_format="%.10g")
    pd.DataFrame(near).to_csv(prefix+"_limits.csv",index=False,float_format="%.12g")
    np.savez_compressed(prefix+".npz",**store)


if __name__=="__main__":
    name,mode = sys.argv[1:]
    inventory(name,atomic() if mode=="atomic" else molecules(mode))
