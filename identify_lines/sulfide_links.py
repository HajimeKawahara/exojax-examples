"""Cross-check AYT2 levels, HITRAN H2S widths and overlapping methane."""

from collections import defaultdict

import numpy as np
import pandas as pd

from catalog import C
from hitran_lines import strength


def catalog(file,iso,gas,low,high):
    fields = "id iso wav int A El air n h2 nh shift_h2 he ne shift_he".split()
    d = pd.read_csv("data/"+gas+"_width.csv",names=fields,na_values="#")
    raw = [s for s in open("data/"+file) if s[:3]==iso and low<=float(s[3:15])<=high]
    # The HTTP service reports an extra byte per row. Check the entire
    # returned set against independent fixed-width file captures.
    keys = [(3,15),(15,25),(25,35),(45,55)]
    a = np.array([[float(s[i:j]) for i,j in keys] for s in raw])
    b = d[["wav","int","A","El"]].to_numpy()
    i,j = [np.lexsort(z.T[::-1]) for z in (a,b)]
    np.testing.assert_allclose(a[i],b[j],rtol=1.e-12,atol=0.)
    d = d.iloc[j].reset_index(drop=True)
    return d,[raw[k] for k in i]


def labels(row):
    return tuple(int(float(t)) for t in row.split())


def main():
    d,raw = catalog("candidates.par","311","h2s",4050.,6850.)
    c,_ = catalog("hitran/CH4.par"," 61","ch4",6120.,6170.)
    assert c.h2.isna().all() and c.he.isna().all()
    assert np.isfinite(d[["h2","he","nh","ne"]]).all().all()
    d["s1300"] = strength(d,1300.)
    lookup = defaultdict(list)
    for i,s in enumerate(raw):
        u,l,j,k = (s[i:i+15] for i in (67,82,97,112))
        lookup[labels(u+j),labels(l+k)].append(i)
    h = pd.DataFrame(dict(np.load("data/methane.npz")))
    h = h[h.wav.between(4050.,6850.)].copy()
    h["S"] = strength(h,1300.)
    h = h[h.S>=1.e-24]
    e = "mceg/evidence/"
    a = pd.concat([pd.read_csv(e+"ayt"+k+".csv") for k in ("","K")])
    targets = np.r_[pd.read_csv(e+"open.csv").target,1.98139,1.62640]
    rows = []
    for t in targets:
        near = a[abs(C*np.log(1.e4/t/a.nu))<50.]
        for r in near.itertuples():
            key = labels(r.u_labels),labels(r.l_labels)
            b = d.loc[lookup[key]]
            b = b[abs(b.wav-r.nu)<.15]
            x = h[abs(h.wav-r.nu)<.02].nlargest(1,"S")
            row = dict(target=t,u=r.u,l=r.l,nu=r.nu,S=r.S,vel=C*np.log(1.e4/t/r.nu),
                       upper=r.u_labels,lower=r.l_labels,levels=r.u_source+r.l_source,
                       matches=len(b),ch4=x.wav.max(),ch4_S=x.S.max())
            if len(b)==1:
                line = b.iloc[0]
                width = (.85*line.h2*(296./1300.)**line.nh+.15*line.he*(296./1300.)**line["ne"])/1.01325
                row.update(hit=line.wav,dv=C*np.log(r.nu/line.wav),A_ratio=line.A/r.A,
                           S_ratio=line.s1300/.9498841/r.S,gh=line.h2,nh=line.nh,ge=line.he,
                           ne=line["ne"],width_ratio=width/(.07*(296./1300.)**.5))
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv("sulfide_links.csv",index=False,float_format="%.12g")
    print(len(d),len(c),len(out),sum(out.matches==1))


if __name__=="__main__":
    main()
