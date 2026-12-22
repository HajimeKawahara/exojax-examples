"""Predict other water lines before testing a common shift of five linked levels."""

from pathlib import Path

import numpy as np
import pandas as pd

from catalog import BASE,partition,states,strengths

FAMILY = (426250,444245,474081,491319,519677)
BLOCKS = (7,8,9,15,27,32,42,43,44,45,46)
# Inspect these three NSO files only after recording the predictions.
NEW = (729,933,951)


def delta():
    data = Path("data/S0022285206000646-mmc1.txt").read_text().splitlines()
    peak = float(next(row for row in data if row.strip().startswith("4306.")).split("(")[0])
    w = states()["w24"]
    return peak-(w[426250]-w[395348])


def lines(b):
    path = f"data/torch{b}.npz" if b<40 else f"data/spot{b}.npz"
    z = states()
    with np.load(path) as a:
        u,l,A = [a[k] for k in ("u","l","A")]
    e,w = z["pok"],z["w24"]
    nu = e[u]-e[l]
    err = np.hypot(z["werr"][u],z["werr"][l])
    n = np.minimum(z["nlab"][u],z["nlab"][l])
    use = (err<.01)&(n>=2)
    ref = np.where(use,w[u]-w[l],nu)
    change = np.isin(u,FAMILY).astype(int)-np.isin(l,FAMILY)
    return pd.DataFrame(dict(u=u,l=l,A=A,nu=nu,w24=w[u]-w[l],reference=ref,
                      err=err,n=n,step=change,proposed=ref+change*delta(),
                      el=e[l],g=z["g"][u],eu=e[u]))


def strength(d,t):
    return strengths(t,d.A.values,d.g.values,d.nu.values,d.el.values,partition(BASE))


def inventory():
    sample = []
    for b in BLOCKS:
        d = lines(b)
        g = d[d.u.isin(FAMILY)|d.l.isin(FAMILY)].copy()
        g["block"] = b
        g["cold"] = strength(g,1500)
        g["hot"] = strength(g,3000)
        g["power"] = g.A*g.g*g.nu*np.exp(-1.438776877*g.eu/3000)
        g["fresh"] = np.any([(g.proposed>x)&(g.proposed<x+6) for x in NEW],axis=0)
        sample.append(g)
    return pd.concat(sample).sort_values(["block","hot"],ascending=[True,False])


def assignments():
    a = pd.read_csv("data/laboratory.dat")
    a = a[a.u.isin(FAMILY)|a.l.isin(FAMILY)].copy()
    w = states()["w24"]
    a["w24"] = w[a.u]-w[a.l]
    a["step"] = a.u.isin(FAMILY).astype(int)-a.l.isin(FAMILY)
    a["proposed"] = a.w24+delta()*a.step
    a["accepted"] = a.signed_nu>0
    a["lab"] = ~a.source.str.contains("virt")
    a["old_error"] = a.w24-a.signed_nu.abs()
    a["new_error"] = a.proposed-a.signed_nu.abs()
    return a


if __name__=="__main__":
    d = inventory()
    a = assignments()
    # The internal chain keeps all four observed spacings.
    within = a.query("accepted and lab and step==0")
    assert len(within.drop_duplicates(["u","l"]))==4
    assert (within.w24==within.proposed).all()
    print(delta(),len(d),len(a),len(within))
    print(d.query("fresh and n>=2 and err<.01").nlargest(5,"hot")[
          ["u","l","reference","proposed","hot"]].to_string(index=False))
    for name,df in (("lines",d),("links",a)):
        df.to_csv("r22_"+name+".csv",index=False,float_format="%.12g")
