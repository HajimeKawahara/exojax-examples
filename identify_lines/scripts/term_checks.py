"""Cross-check term corrections against two calculations and two rotation sequences."""

import numpy as np
import pandas as pd

from catalog import states


def levels():
    z = states()
    net = pd.read_csv("mceg/evidence/network.csv",index_col="level")
    matched = net[(net.status=="exact") & ~net.labels.duplicated(False)].copy()
    # Reject ambiguous BT2 labels, wrong symmetry, weight and large mismatches.
    bt = pd.read_csv("data/1H2-16O__BT2.states.bz2",sep=r"\s+",header=None,index_col=0,
                     na_values="*",usecols=[0,1,2,3,9,10,11,12,13,14]).dropna()
    bt["labels"] = bt[[10,11,12,3,13,14]].astype(int).astype(str).agg(" ".join,axis=1)
    b = bt[~bt.labels.duplicated(False)].set_index("labels").reindex(matched.labels)
    matched["pok"] = z["pok"][matched.index]
    matched["calc"] = z["calc"][matched.index]
    matched["bt2"] = b[1].values
    good = ((b[9].values == matched.symmetry) & (b[2].values == z["g"][matched.index])
            & ((matched.bt2-matched.pok).abs() < 5.))
    matched.loc[~good,"bt2"] = np.nan
    matched[["a","b","c","J","Ka","Kc"]] = z["labels"][matched.index]
    matched["branch"] = matched.Ka+matched.Kc-matched.J
    tests = pd.concat([pd.read_csv("mceg/evidence/"+name+".csv") for name in
                       ("transitions","neighbor_lines")])
    rev = pd.read_csv("mceg/evidence/revisions.csv")
    matched["held"] = matched.index.isin(np.r_[tests.u,rev.level])
    matched["tight"] = (matched.factor>0) & (matched.factor*matched.unc<=.01) & (matched.n>=2)
    matched["proposed"] = matched.index.map(tests.drop_duplicates("u").set_index("u").du)
    return matched


def estimate(levels, fixed):
    for _,g in levels.groupby(["a","b","c",fixed,"branch"]):
        j = g.J.to_numpy()
        x = j*(j+1)
        train = (~g.held & g.tight).to_numpy()
        for source in ("calc","bt2"):
            error = (g.pok-g[source]).to_numpy()
            y = error+g.delta.to_numpy()
            for k,level in enumerate(g.index):
                use = train & (abs(j-j[k])<=6) & (j!=j[k]) & np.isfinite(y)
                if not np.isfinite(error[k]) or use.sum()<4 or not j[use].min()<j[k]<j[use].max():
                    continue
                xx,yy = x[use]-x[k], y[use]
                a,b = np.where(xx[:,None]>xx)
                slope = np.median((yy[a]-yy[b])/(xx[a]-xx[b]))
                center = np.median(yy-slope*xx)
                scatter = 1.4826*np.median(abs(yy-slope*xx-center))
                yield dict(level=level,fixed=fixed,source=source,delta=center-error[k],
                           scatter=scatter,n=len(xx),low=(xx<0).sum(),high=(xx>0).sum(),
                           neighbors=" ".join(map(str,g.index[use])))


if __name__=="__main__":
    d = levels()
    fits = pd.DataFrame(row for k in ("Ka","Kc") for row in estimate(d,k))
    fits = fits.join(d[["delta","held","tight","proposed"]].rename(columns={"delta":"w24"}),on="level")
    fits["error"] = fits.delta-fits.w24
    fits.to_csv("term_checks.csv",index=False,float_format="%.10g")
    for key,sub in fits[fits.tight & ~fits.held & (fits.scatter<.03)].groupby(["fixed","source"]):
        print(key,len(sub),np.round(np.quantile(sub.error.abs(),[.5,.9,.95]),5),
              (sub.error.abs()>.1).sum())
