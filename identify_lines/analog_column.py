"""Predict unsmoothed opacity changes for the independent L dwarf sample."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

from ammonia_transfer import UPPER,delta,family
from blends import opacity
from catalog import C
from hydrides import iron
from narrow import variants
from opacity import water_lines
from source_library import changes,local,trace
from sulfide_profiles import responses
from sulfur import depth
from t6_trace import Column

E = Path("mceg/evidence")


def make(m):
    # Use one fixed column for all objects. Only contrast, broadening,
    # throughput, velocity and atmospheric transmission are fitted later.
    o = Column(dict(np.load(f"data/op_A{m}.npz")))
    o.m,o.component = m,"A"
    o.p = np.r_[np.log([600./500.,400./700.,10./4.]),np.zeros(4)]
    o.lines = water_lines(o.grid,o.bg["cutoff"],o.bg["wings"])
    parts = dict(h2s=20.*depth(o,None),ch4=5.*trace(o,"HITEMP")["full"],
                 nh3=trace(o,"NHfull")["full"])
    if m>=99:
        parts["feh"] = .001*iron(o)
    if m<=78:
        parts["minor"] = 4.e-4/74.*opacity(o,"13C-16O")
    o.tau = o.optical_depth(o.p)+sum(parts.values())
    o.flux = o.emit(o.tau)
    norm = np.quantile(o.flux,.8)
    o.observe = lambda f,p:f[::-1]/norm
    o.y = o.flux[::-1]/norm
    out = {"no_"+k:o.response(-a) for k,a in parts.items()}
    out.update(changes(o))
    out.update(local(o,{},list(parts.values())))
    if m in (81,82):
        lines = family()
        pair = lines.u.isin(UPPER[:2])
        out["old_pair"] = o.response(delta(o,lines[pair],1.))
        out["old_others"] = o.response(delta(o,lines[~pair],1.))
    if m==90:
        out.update(responses(o,dict(h2s=20.),list(parts.values()),controls=False))
    if m==110:
        net = pd.read_csv(E/"network.csv",index_col="level")
        prior = pd.read_csv(E/"spin_prior.csv")
        out["pair"] = o.level_response(variants(1.62739,net,prior)["proposal"])
        line = .001*iron(o,lambda x:abs(C*np.log(1.e4/x/1.62739))<3.)
        out["extra_feh"] = o.response(line)
    if Path(f"data/traceMMfull_{m}_A.npz").is_file():
        out["mm"] = o.response(5.*trace(o,"MMfull")["full"]-parts["ch4"])
    assert all(np.isfinite(a).all() and (name.startswith("blend_") or (o.y+a).min()>0.)
               for name,a in out.items())
    return dict(grid=C*np.log(1.e4/o.grid[::-1]),flux=o.y,**out)


if __name__=="__main__":
    label,*orders = sys.argv[1:]
    for m in map(int,orders):
        data = make(m)
        np.savez_compressed(f"{label}_{m}.npz",**data)
        print(m,len(data),data["flux"].min(),[k for k in data if not k.startswith("blend_")],flush=True)
