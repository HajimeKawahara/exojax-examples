"""Compare visits per star and measure the night sky on its own wavelength grid."""

import numpy as np
import pandas as pd

from apogee_rv import C, E, R, spectrum
from feh_scales import REFS, TARGET

BLUE = 1.51877
CONTROL = 1.52085


def coverage(reg):
    oh = np.loadtxt("data/rousselot.dat")
    for t in (BLUE,TARGET):
        v = C*np.log(oh[:,0]/(1.e4*t))
        group = (abs(v)<80)&(oh[:,1]>10)
        assert group.sum()==2
        center = np.average(v[group],weights=oh[group,1])
        for r in reg.itertuples():
            d = spectrum(r)
            x = C*np.log(d["w"]/t)
            i = (abs(x-center)<25.)&np.isfinite(d["sky"])
            h = d["sky"][i]
            j = np.argmax(h)
            stellar = r.rv-r.bc
            flux = np.median(d["f"][d["good"]])
            yield dict(name=r.file,target=t,star=r.apogee_id,primary=r.primary,topo=stellar,
                       separation=np.min(abs(stellar-v[group])),prediction=center,
                       peak=x[i][j],height=h[j]/flux,offset=x[i][j]-center)


def scores():
    for trial in ("ap","rep"):
        for band in ("B","H"):
            d = pd.concat(pd.read_csv(E/f"{trial}{band}{t}.csv") for t in (15,18,21))
            d["primary"] = trial=="ap"
            a = d.drop_duplicates(["name","temp"]).reset_index(drop=True)
            best = a.loc[a.groupby("name").noise.idxmin(),["name","temp"]]
            assert best.name.is_unique and len(best)==d.name.nunique()
            match = d.merge(best,validate="m:1")
            assert not match.duplicated(["name","target","proposal"]).any()
            yield match.assign(selected=match.temp,temp=0)
            yield d


def report(d):
    for (primary,t,temp),g in d.groupby(["primary","target","temp"]):
        main = t in (BLUE,TARGET)
        if main:
            g = g.merge(sky[["name","target","separation"]],validate="m:1")
        rules = {"covered":g.core>=2}
        if main and temp==0:
            rules.update(clean=g.clean>=2,stable=g.star.isin(stable),
                         away=g.separation>2*C/R,quiet=(g.clean>=2)&(g.separation>2*C/R)&(abs(g.sky)<.5))
        for rule,mask in rules.items():
            for prop,p in g[mask&(g.core>=2)].groupby("proposal"):
                if t==CONTROL and prop not in ("shift","reverse","omit"):
                    continue
                if not main and t!=CONTROL and prop not in ("no_strong","no_triplet"):
                    continue
                s = p.groupby("star")[["gain","q","residual","change","area","noise"]].median()
                yield dict(primary=primary,target=t,temp=temp,selection=rule,proposal=prop,
                           visits=len(p),stars=len(s),improved=(s.gain>0).sum(),
                           positive=(s.residual>0).sum(),**s.median().to_dict())


if __name__=="__main__":
    rv = pd.concat(pd.read_csv(E/f"apache{k}_rv.csv") for k in ("RV","Check"))
    spans = rv.groupby("name").rv.agg(["max","min"])
    stable = spans.index[spans["max"]-spans["min"]<5.]
    reg = pd.read_csv(E/"apogee_visits.csv").merge(rv[["file","rv","corr","agree","leave"]],validate="1:1")
    reg = reg.query("leave<=2 and agree>=5 and corr>=.15")
    sky = pd.DataFrame(coverage(reg))
    sky.to_csv("apogee_sky.csv",index=False,float_format="%.9g")
    d = pd.concat(scores(),ignore_index=True)
    assert set(d.name)==set(reg.file)
    d = d[(d.target.isin([TARGET,BLUE,CONTROL]))|
          ((d.proposal=="no_strong")&np.any(abs(d.target.values[:,None]-REFS)<1.e-7,axis=1))|
          (d.proposal=="no_triplet")]
    d[d.temp==0].drop_duplicates(["name","order"])[
        ["name","order","selected","noise"]].to_csv("apogee_chosen.csv",index=False)
    stats = pd.DataFrame(report(d))
    assert (stats[stats.temp==0].visits<=stats[stats.temp==0].primary.map({True:24,False:70})).all()
    stats.to_csv("apogee_preferred.csv",index=False,float_format="%.9g")
    x = d[(d.temp==0)&(d.target.isin([TARGET,BLUE]))&(d.core>=2)]
    p = x.groupby(["star","target","primary","proposal"]).gain.median().unstack("primary")
    p.columns = ["repeat","first"]
    p.dropna().to_csv("apogee_matched.csv",float_format="%.9g")
    print("RV spans above 5 km/s",spans.index.difference(stable).to_list())
    print(sky.groupby("target")[["height","offset","separation"]].median())
