"""Fit held-out water and gas responses using projected cross-products."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

E = Path("mceg/evidence")
PARAM = ["weak","width","position","all_water","cool","no_ch4","HITEMP","co_column"]
GAS = ["all_water","no_ch4","HITEMP","co_column"]
SETS = dict(line=["weak"],width=["width"],low=["cool"],bulk=["all_water"],
            atmosphere=GAS,shape=GAS+["width","cool"],full=GAS+["width","cool","weak"])


def matrices(m):
    def read(tag,kind):
        return pd.read_csv(E/f"{tag}{m}_{kind}.csv")
    keys = ["file","civil","component","order","target"]
    gram = read("norm","profiles").set_index(keys)
    d = read("norm","scores").set_index(keys+["proposal"]).sort_index()
    ref = read("rrScale","scores").query("scenario=='reference' and proposal in @PARAM")
    r = ref.set_index(keys+["proposal"]).sort_index()
    assert d.index.is_unique and d.index.equals(r.index) and gram.index.is_unique
    np.testing.assert_allclose(d[["score","q","change"]],r[["score","q","change"]],
                               atol=1.e-8,equal_nan=True)
    for k,g in d.reset_index().groupby(keys):
        a = g.set_index("proposal").loc[PARAM]
        b = gram.loc[k]
        matrix = np.array([[b[i+"__"+j] if i+"__"+j in b else b[j+"__"+i]
                            for j in PARAM] for i in PARAM])
        np.testing.assert_allclose(matrix.diagonal(),a.q,atol=1.e-9)
        assert np.linalg.eigvalsh(matrix)[0]>-1.e-7
        yield dict(zip(keys,k)),matrix,a.score.to_numpy(),a.change.to_numpy(),a.observed.iloc[0]


def estimate(matrix,h,terms):
    idx = [PARAM.index(n) for n in terms]
    # Unit coefficients span the finite response in each direction. Allow a
    # 30% change in methane and interpolation between its two lists.
    lo = np.array([0. if k=="HITEMP" else -.3 if k=="no_ch4" else -1. for k in terms])
    hi = np.array([.3 if k=="no_ch4" else 1. for k in terms])
    root = np.linalg.cholesky(matrix[np.ix_(idx,idx)]+1.e-7*np.eye(len(idx)))
    result = lsq_linear(root.T,np.linalg.solve(root,h[idx]),bounds=(lo,hi),method="bvls")
    assert result.success
    x = np.zeros(len(PARAM))
    x[idx] = result.x
    return x


def transfer(items):
    for i,(meta,g,h,response,obs) in enumerate(items):
        for fold in ["site","order"]:
            train = [(r[1],r[2]) for j,r in enumerate(items) if i!=j and
                     (fold=="site" or meta["order"]!=r[0]["order"])]
            if not train:
                continue
            normal,score = (np.sum(a,axis=0) for a in zip(*train))
            for name,terms in SETS.items():
                x = estimate(normal,score,terms)
                # Does an additional local 10% weakening help after transfer?
                r = h-g@x
                yield dict(**meta,fold=fold,model=name,controls=len(train),observed=obs,
                           change=x@response,gain=x@(h+r),extra=2*r[0]-g[0,0],
                           fixed=2*h[0]-g[0,0],q=g[0,0],**dict(zip(PARAM,x)))


if __name__=="__main__":
    groups = {}
    for m in [76,77,78]:
        for item in matrices(m):
            meta = item[0]
            groups.setdefault((meta["file"],meta["component"]),[]).append(item)
    assert all(len({r[0]["target"] for r in a})==len(a) for a in groups.values())
    d = pd.DataFrame(row for items in groups.values() for row in transfer(items))
    assert d.target.nunique()==14
    # Take the median within a date before counting successes.
    keys = ["civil","order","target","fold","model"]
    d.groupby(keys).median(numeric_only=True).reset_index().to_csv(
        "strength_days.csv",index=False,float_format="%.10g")
