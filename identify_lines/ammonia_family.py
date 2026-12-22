"""Map revised CoYuTe lines to empirical states, NH3 branches and HITRAN."""

import numpy as np
import pandas as pd

from catalog import C,partition,strengths
from hitran_lines import DTYPE
from hotparts import DIR,LISTS

SITE = 2.18466
UPPER = [1373115,1947768,1283122,1021467,1373127,967667]


def empirical():
    d = pd.read_parquet("data/hr/NH3__14N-1H3__CoYuTe.parquet")
    d = d[d.nu.between(4050.,6800.)].copy()
    levels = pd.read_csv("mceg/evidence/coyute_levels.csv")
    idx = levels.set_index(["J","sym","block"])
    assert idx.index.is_unique
    for col,tag in [("u","'"),("l",'"')]:
        keys = pd.MultiIndex.from_frame(d[[k+tag for k in ["J","Grve","nblock"]]])
        match = idx.reindex(keys)
        d[col] = match.id.values
        d[col+"j"] = d["J"+tag]
        d[col+"k"] = d["K"+tag]
        for version in ["current","old","initial"]:
            d[col+version] = match[version].values
    count = len(d)
    d = d.dropna(subset=["u","l"]).copy()
    d[["u","l"]] = d[["u","l"]].astype(int)
    print("State matches",len(d),count,flush=True)
    for key in ["current","old","initial"]:
        d[key] = d["u"+key]-d["l"+key]
    np.testing.assert_allclose(d.nu,d.current,atol=3.e-6,rtol=0.)
    np.testing.assert_allclose(d['E"'],d.lcurrent,atol=3.e-6,rtol=0.)
    d["change"] = d.current-d.old
    d["wave"] = 1.e4/d.current
    d["dv"] = C*np.log(d.old/d.current)
    d["family"] = (d["n1'"].eq(0)&d["n2'"].eq(1)&d["n3'"].eq(1)&d["n4'"].eq(0)&
                   (d[['n1"','n2"','n3"','n4"']].sum(axis=1)==0)&(d.uj==d.lj+1)&(d.uk==d.lk+1))
    pf = partition(str(DIR/LISTS["NH3"]))
    for t in [1000,1300,1800]:
        d["s"+str(t)] = strengths(t,d.A.values,d["g'"].values,d.nu.values,d.lcurrent.values,pf)
    keep = ["u","l","uj","uk","lj","lk","wave","current","old","initial","change","dv","unc",
            "A","lcurrent","s1000","s1300","s1800","family"]
    return d[keep]


def hitran(d):
    raw = np.fromfile("data/candidates.par",dtype=DTYPE)
    h = raw[(raw["id"].astype(int)==11)&(raw["iso"]==b"1")]
    nums = [a for a in ["wav","A","El"] if a in h.dtype.names]
    assert len(nums)==3
    z = pd.DataFrame({k:h[k].astype(float) for k in nums})
    for key in ["locu","locl","globu","globl","ierr","iref"]:
        z[key] = np.char.strip(h[key].astype(str))
    for tag,labels in [("u","locu"),("l","locl")]:
        z[[tag+"j",tag+"k"]] = z[labels].str.extract(r"^(\d+)\s+(\d+)").astype(float)
    # Match quantum numbers and lower energies, allowing the HITRAN zero
    # at the lowest physical state. Do not prefer a catalogue by its position.
    z = z[z.A>0].rename(columns={"A":"A_hitran"})
    a = d.merge(z,on=["uj","uk","lj","lk"])
    zero = np.median(a.loc[abs(a.current-a.wav)<.002,"lcurrent"]-
                     a.loc[abs(a.current-a.wav)<.002,"El"])
    assert abs(zero-.7934)<.005
    a = a[abs(a.lcurrent-a.El-zero)<.02].copy()
    a = a[(a.A/a.A_hitran).between(.25,4.)]
    a = a[np.min(abs(a[["current","initial","old"]].values-a.wav.values[:,None]),axis=1)<1.5]
    use = ~(a.duplicated(["u","l"],keep=False)|a.duplicated("wav",keep=False))
    return a[use]


if __name__=="__main__":
    d = empirical()
    z = hitran(d)
    family = d[d.family|d.u.isin(UPPER)]
    h = z[z.family|z.u.isin(UPPER)]
    for label,data in [("branch",family),("hitran",h)]:
        data.sort_values(["u","l"]).to_csv("ammonia_"+label+".csv",index=False,float_format="%.12g")
    print("Branch, matched and same upper",len(family),len(h),d.u.isin(UPPER).sum())
    a = h[abs(C*np.log(h.wave/SITE))<55]
    print(a.nlargest(8,"s1300")[["u","l","current","old","wav","s1300"]].to_string(index=False))
