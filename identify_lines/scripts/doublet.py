"""Transfer a tentative water spin splitting across five lines."""

import sys

import numpy as np
import pandas as pd

from shared_terms import GRID, local_modes
from source_library import local, make, trace
from spin_prior import PAIRS, UPPER

CENTERS = {87:[2.0561903],100:[1.783361],110:[1.62739,1.6340953],120:[1.500935]}


def scan(o,record,parts):
    out = local(o,record,parts)
    net = pd.read_csv("mceg/evidence/network.csv",index_col="level")
    predictions = pd.read_csv("mceg/evidence/spin_prior.csv").drop_duplicates("case").set_index("case")
    def offsets(case):
        return dict(zip(UPPER,predictions.loc[case,["do","dp"]]))
    lower = {}
    for pair,t in zip(PAIRS[o.m],CENTERS[o.m],strict=True):
        for i,j in zip(UPPER,pair):
            nu = o.lines.query("u==@i and l==@j").nu.item()
            assert abs(1.e4/nu-t)<.0001 and net.loc[j,"unc"]<.001
            lower[j] = net.loc[j,"delta"]
        if o.m==87 or t==1.6340953:
            modes,_ = local_modes(o,(t,*UPPER,*pair))
            out.update({f"blend_pair{k}":a for k,a in enumerate(modes.T)})
    fixed = lower|offsets("blend")
    for case in predictions.index:
        out[case] = o.level_response(lower|offsets(case))
    for k,du in enumerate(GRID):
        # Keep the spin gap fixed while allowing a common energy error.
        out[f"pair{k}"] = o.level_response(lower|{i:du+fixed[i]-fixed[227978] for i in UPPER})
    if o.m==120:
        # The overlapping J=19 para level has one virtual constraint.
        other = {i:net.loc[i,"delta"] for i in (307804,339360,326824,345419)}
        out["j19"] = o.level_response(other)
        out["both"] = o.level_response(other|fixed)
        out["both_fixed"] = o.level_response(other|lower|offsets("fixed_para"))
    if o.m==110:
        # Recompute each joint opacity before solving the transfer equation.
        tau = o.tau
        changes = {"HITEMP":record["ch4"]*trace(o,"HITEMP")["full"]-parts[1],
                   **{"no_"+k:-p for k,p in zip(("h2s","ch4","feh","nh3"),parts,strict=True)}}
        for name,diff in changes.items():
            o.tau = tau+diff
            out["joint_"+name] = o.level_response(fixed)
        o.tau = tau
    assert np.max(abs(out["blend"]))>0.
    return out


if __name__=="__main__":
    name,m,ch4,nh3 = sys.argv[1:]
    make(name,int(m),ch4,None if nh3=="0" else nh3,scan,ch4=="MMfull",CENTERS[int(m)])
