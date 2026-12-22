"""Verify the transition key across MM releases and retain alternative energies."""

import numpy as np
import pandas as pd

from hotparts import DIR, LISTS


def read(suffix):
    p = DIR/(LISTS["CH4"]+suffix+".states.bz2")
    d = pd.read_csv(p,sep=r"\s+",header=None,index_col=0,
                    usecols=[0,1,2,3,4,6,7,8,21,32,33])
    np.testing.assert_array_equal(d.index,np.arange(1,9155209))
    return d


if __name__=="__main__":
    ref = read("__20240113")
    d = read("")
    for k in [2,3,6,7,8,21,33]:
        print("Field",k,"changes",(ref[k]!=d[k]).sum(),flush=True)
        if k in (2,3,6):
            np.testing.assert_array_equal(d[k],ref[k])
    np.testing.assert_allclose(d[33],ref[33],rtol=0,atol=1.e-6)
    np.testing.assert_array_equal(d[1],np.load("data/CH4_states.npz")["e"])
    change = d[1]-ref[1]
    rows = []
    for (a,b),idx in d.groupby([ref[32],d[32]]).groups.items():
        x = abs(change.loc[idx])
        rows.append(dict(previous=a,current=b,levels=len(x),shifted=(x>5.e-7).sum(),
                         above_01=(x>.01).sum(),above_10=(x>.1).sum(),max_shift=x.max()))
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv("mm_versions.csv",index=False,float_format="%.10g")
    keep = (abs(change)>5.e-7)|(abs(d[1]-d[33])>.01)
    d.loc[keep,[1,2,3,4,6,7,8,32,33]].rename(columns={
        1:"current",2:"weight",3:"J",4:"unc",6:"sym",7:"polyad",8:"index",32:"source",33:"theory"
    }).assign(old=ref[1],old_unc=ref[4],old_source=ref[32],change=change).to_csv(
        "mm_levels.csv",index_label="id",float_format="%.12g")
    np.savez_compressed("mm_rel.npz",old=ref[1].values,old_unc=ref[4].values,
                        calc=d[33].values,marvel=d[32].eq("Ma").values)
