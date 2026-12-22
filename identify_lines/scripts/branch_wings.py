"""Test the opposite wing of each potential water blend in the open sample."""

from pathlib import Path

import numpy as np
import pandas as pd

from exojax.utils.information import orthramp

E = Path("mceg/evidence")
ORDERS = (76,77,79,103)
SITES = (2.34201,2.34465,2.32392,2.24378,1.73535)
C = 299792.458


def lines():
    # Match HITRAN by both ro-vibrational assignments, independent of strength.
    d = pd.concat([pd.read_csv(E/f"series{m}_lines.csv").assign(order=m) for m in ORDERS])
    d = d[d.site.isin(SITES)].copy()
    assert len(d)==6
    z = np.load("data/levels.npz")["labels"]
    def label(k):
        return " ".join(map(str,z[k]))
    names = {(label(r.u),label(r.l)):(r.u,r.l) for r in d.itertuples()}
    obs = []
    for s in Path("data/hitran/H2O.par").read_text().splitlines():
        if s[:3]!=" 11":
            continue
        key = tuple(" ".join((s[i:i+15]+s[i+30:i+45]).split()) for i in (67,82))
        if key in names:
            u,l = names[key]
            obs.append(dict(u=u,l=l,hitran=float(s[3:15]),A_hitran=float(s[25:35]),
                            air=float(s[35:40]),quality=s[127:133]))
    d = d.merge(pd.DataFrame(obs),how="left",validate="1:1")
    d["w24"] = d.nu+d.du-d.dl
    assert np.isfinite(d.hitran).all() and abs(d.hitran-d.w24).max()<.005
    d["A_ratio"] = d.A_hitran/d.A
    d["dv"] = C*np.log(1.e4/d.hitran/d.site)
    d["labels"] = [label(r.u)+" <- "+label(r.l) for r in d.itertuples()]
    bt = pd.concat([pd.read_csv(f"data/bt2{lo}.dat") for lo in ("03500","05500")])
    d = d.merge(bt,how="left",validate="1:1")
    ucl = pd.read_csv(E/"ucl.csv",index_col="level")
    d["uid"],d["lid"] = d.u.map(ucl.ucl),d.l.map(ucl.ucl)
    uc = pd.read_csv("data/1H2-16O__UCLH2O296.trans.bz2",sep=r"\s+",
                     names=["uid","lid","A_ucl","reference"])
    d = d.merge(uc,how="left",validate="1:1")
    net = pd.read_csv("data/edges.dat")
    direct = net[net.signed_nu>0].groupby(["u","l"]).signed_nu.agg(["min","max","size"])
    d = d.merge(direct,left_on=["u","l"],right_index=True,how="left",validate="1:1")
    # Audit the granularity of the two delivered broadening tables.
    for gas in ("H2","He"):
        path = Path(f"data/1H2-16O__{gas}.broad")
        types = pd.Series([s.split()[0] for s in path.read_text().splitlines()]).value_counts()
        assert types.to_dict()=={"a1":100,"a0":51}
        d["a3_"+gas] = types.get("a3",0)
    assert "23731" in Path("data/1H2-16O__POKAZATEL.def").read_text()
    return d


def halves(d,t,mid):
    # Use a fixed diagnostic scale. The nested comparisons are not independent.
    choices = [c for c in d if c.startswith(("strength","width"))]
    for (file,civil,c),z in d.groupby(["file","civil","component"]):
        v = z.v.to_numpy()-mid
        for cut in (.65,.85,.95):
            eligible = (z.tr.to_numpy()>=cut)&(abs(v)>=6.)&(abs(v)<=44.)
            if min((eligible&(v<0)).sum(),(eligible&(v>0)).sum())<8:
                continue
            for side,idx in [("blue",v<0),("red",v>0)]:
                use = eligible&idx
                def pad(a):
                    return np.pad(np.asarray(a)[use],[(0,32-use.sum()),(0,0)][:a.ndim])/.02
                r,g = pad(z.residual),pad(z[choices])
                base = pad(np.column_stack([np.ones(len(z)),v/44]))
                for n in (0,1,2):
                    if n==0:
                        gains = ((2*r[:,None]-g)*g).sum(axis=0)
                    else:
                        q = orthramp(r,base[:,:n],g,np.ones(32))
                        gains = np.asarray(2*q["score"]-q["q"])
                    yield dict(target=t,civil=civil,component=c,file=file,cut=cut,side=side,
                               terms=n,pixels=use.sum(),unchanged=0.,**dict(zip(choices,gains)))


def transfer(d):
    # Learn on one wing in other seasons. Test the opposite wing by date.
    keys = ["target","cut","terms","side","civil"]
    cols = ["unchanged"]+[k for k in d if k.startswith(("strength","width"))]
    a = d.groupby(keys)[cols].median().reset_index()
    for (t,cut,n),g in a.groupby(keys[:3]):
        assert len(g)==2*g.civil.nunique()
        for season,test in g.groupby(g.civil//10000):
            other = g[g.civil//10000!=season]
            if other.empty:
                continue
            for side,z in test.groupby("side"):
                train = other[other.side!=side]
                for kind in ("width","strength"):
                    options = ["unchanged"]+[k for k in cols if k.startswith(kind)]
                    best = train[options].median().idxmax()
                    for r in z.itertuples():
                        yield dict(target=t,cut=cut,terms=n,side=side,kind=kind,civil=r.civil,
                                   training_dates=len(train),choice=best,projected=getattr(r,best))


if __name__=="__main__":
    d = lines()
    d.to_csv("wing_lines.csv",index=False,float_format="%.12g")
    rows = []
    for m,sites in d.groupby("order"):
        x = pd.read_csv(E/f"rrSeries{m}_profiles.csv")
        for t,s in sites.groupby("site"):
            rows.extend(halves(x[x.target==t],t,np.average(s.dv,weights=s.S)))
    a = pd.DataFrame(rows)
    assert set(a.target)==set(SITES)
    a.to_csv("wing_scores.csv",index=False,float_format="%.9g")
    b = pd.DataFrame(transfer(a))
    b.to_csv("wing_transfer.csv",index=False,float_format="%.9g")
    print(b[(b.cut==.85)&(b.terms==1)].groupby(["target","kind","side","choice"]).size())
