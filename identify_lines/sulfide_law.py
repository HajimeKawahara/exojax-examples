"""Check the published H2S broadener fits against HITRAN and selected AYT2 lines."""

import numpy as np
import pandas as pd

from check_atlas import C


def widths(j,ka):
    # Tan et al. (2022) H2S fits and the HITRAN endpoint rules.
    def pade(x,a,b):
        return np.polyval(a[::-1],x)/np.polyval(b[::-1],x)
    q = j+.2*ka
    he = pade(np.clip(q,1.,30.),[18.04211,13.10827,-2.96011,.70801],
              [1.,405.14936,-.36953,-4.27884,1.77897])
    h2 = pade(np.where(q<=1.2,2.,q),[.01908,1.25017,-1.52728,.93939],
              [1.,-1.89026,-4.80047,6.22612,.81255])
    return h2,he


def levels():
    return pd.read_csv("data/1H2-32S__AYT2.states.bz2",sep=r"\s+",header=None,
                       index_col=0,usecols=[0,1,2,3,7])


def main():
    from sulfide_links import catalog
    d,rows = catalog("candidates.par","311","h2s",4050.,6850.)
    j,ka = np.array([(int(s[113:115]),int(s[116:118])) for s in rows]).T
    h2,he = widths(j,ka)
    assert (d.nh==.70).all() and (d["ne"]==.46).all()
    dh,de = abs(h2-d.h2),abs(he-d.he)
    errors = d.assign(j=j,ka=ka,h2_fit=h2,he_fit=he,dh=dh,de=de)
    out = errors.groupby(["j","ka","h2","he","h2_fit","he_fit"],as_index=False).agg(
        lines=("dh","size"),dh=("dh","max"),de=("de","max"))
    out.to_csv("sulfide_law.csv",index=False,float_format="%.10g")
    print(len(d),(dh<=.00005001).sum(),(de<=.00005001).sum())
    assert (dh[j>=2]<=.00005001).all() and (de<=.00005001).all()
    states = levels()
    a = pd.concat([pd.DataFrame(dict(np.load(f"data/ayt{k}.npz"))) for k in ("","K")])
    targets = np.r_[pd.read_csv("mceg/evidence/open.csv").target,1.98139,1.62640]
    data = []
    for t in targets:
        vel = C*np.log(1.e4/t/a.nu)
        for v in (12.,50.):
            b = a[abs(vel)<v]
            s = b.S.to_numpy()
            j,ka = states.loc[b.l,[3,7]].values.T
            assert np.all((ka>=0)&(ka<=j))
            h2,he = widths(j,ka)
            ratio = (.85*h2*(296./1300.)**.70+.15*he*(296./1300.)**.46)/(
                1.01325*.07*(296./1300.)**.5)
            data.append(dict(target=t,radius=v,lines=len(b),S=s.sum(),
                             low_j=s[j<2].sum()/s.sum(),high_x=s[j+.2*ka>=30].sum()/s.sum(),
                             ratio=np.average(ratio,weights=s),lead_j=j[s.argmax()]))
    audit = pd.DataFrame(data)
    audit.to_csv("sulfide_endpoint.csv",index=False,float_format="%.10g")
    print(audit.groupby("radius").agg({"ratio":["min","max"],"low_j":"max","high_x":"max"}))


if __name__=="__main__":
    main()
