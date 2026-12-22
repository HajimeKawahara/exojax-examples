"""Cross-check three state tables for the same 14NH3 transition indices."""

import numpy as np
import pandas as pd

from hotparts import DIR, LISTS

LABELS = ["parity","sym","block","v1","v2","v3","v4","l3","l4","inv","j","k"]


def read(suffix,start):
    path = DIR/(LISTS["NH3"]+suffix+".states.bz2")
    extra = [4,26,27] if not suffix else [4,25] if start==5 else []
    use = [0,1,2,3,*range(start,start+len(LABELS)),*extra]
    d = pd.read_csv(path,sep=r"\s+",header=None,index_col=0,usecols=sorted(use))
    np.testing.assert_array_equal(d.index,np.arange(1,5095731))
    np.testing.assert_array_equal(d[3],d[start+10])
    return d.rename(columns=dict(zip(range(start,start+len(LABELS)),LABELS)))


if __name__=="__main__":
    d = read("",6)
    print(d[26].value_counts(),flush=True)
    data = dict(current=d[1].values,marvel=d[26].eq("Ma").values,unc=d[4].values)
    rows = []
    for suffix,start,key in [("_v1",4,"initial"),("_20200730",5,"old")]:
        other = read(suffix,start)
        for name in [2,3,*LABELS]:
            n = (d[name]!=other[name]).sum()
            if n:
                print(suffix,name,n,flush=True)
            if name in [2,3,"parity","sym","block"]:
                assert n==0,(suffix,name,n)
        if start==4:
            print("Max difference from last field",np.max(abs(other[1]-d[27])),flush=True)
        data[key] = other[1].values
        if start==5:
            data["old_unc"] = other[4].values
        change = d[1]-other[1]
        for ma,select in [("all",np.ones(len(d),bool)),("Ma",data["marvel"]),("other",~data["marvel"])]:
            x = abs(change[select])
            rows.append(dict(reference=key,source=ma,levels=len(x),shifted=(x>5.e-7).sum(),
                             above_01=(x>.01).sum(),above_10=(x>.1).sum(),max_shift=x.max()))
        del other
    d["old"] = data["old"]
    d["initial"] = data["initial"]
    keep = ((d[1]-d.old).abs()>.0000005)|data["marvel"]
    d[keep].rename(columns={1:"current",2:"weight",3:"J",4:"unc",26:"source",27:"theory"}).to_csv(
        "coyute_levels.csv",index_label="id",float_format="%.12g")
    np.savez_compressed("coyute.npz",**data)
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv("coyute_versions.csv",index=False,float_format="%.9g")
