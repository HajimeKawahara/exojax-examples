"""Transfer an umbral water displacement to orders with different blends."""

import sys

import numpy as np
import pandas as pd

from level_sequence import E,bank,changes,coverage,sample,test,water_lines

U = 276896
DU = -.14
LOWER = {72:245913,77:245909,86:295303,101:245893}


def stars(m):
    if m!=86:
        yield from sample(m)
        return
    from sulfide_sequence import SLOPE,crires,data
    SLOPE[2100] = .045
    fit = pd.read_csv(E/"sulfide_selected.csv").query("target==2.07405").set_index("name")
    for args in list(data(m,"seqWater"))+list(crires(m,.9)):
        if args[0] in fit.index:
            yield fit.at[args[0],"temp"],args


def survey(m):
    l = LOWER[m]
    dl = pd.read_csv(E/"network.csv",index_col="level").at[l,"delta"]
    spectra = list(stars(m))
    for t in sorted({k for k,_ in spectra}):
        o,fixed,gases = bank(m,t)
        o.lines = water_lines(o.grid,o.bg["cutoff"],o.bg["wings"])
        sites,nu,edits,moves = changes(o,U,l,DU,dl)
        guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target,
                                sites.target,1.e4/nu])
        for temp,args in spectra:
            if temp!=t:
                continue
            before,after = (coverage(args,v) for v in [nu,nu+DU])
            if min(before,after)<.3:
                continue
            for r in test((o,fixed,gases,edits),m,t,sites,guard,*args):
                k = r["proposal"]
                if k not in ("peak","rest"):
                    yield dict(**r,u=U,l=l,old=nu,du=DU,shift=moves.get(k,0.),
                               before=before,after=after)


if __name__=="__main__":
    tag,order = sys.argv[1:]
    df = pd.DataFrame(survey(int(order)))
    assert len(df) and df.groupby("name").size().nunique()==1
    df.to_csv(tag+".csv",index=False,float_format="%.10g")
