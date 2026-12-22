"""Screen all Table 4 rows for sensitivity to nearby bad spatial samples."""

import numpy as np
import pandas as pd

from slit_mask import DISCOVERY,frames,wings

OVERLAPS = [(77,2.29393),(82,2.18466),(86,2.08420),(99,1.79740),
            (100,1.78081),(118,1.51877)]


def run():
    sites = pd.read_csv("table4.csv")[["order","rest_um"]]
    sites = pd.concat([sites,pd.DataFrame(OVERLAPS,columns=sites.columns)])
    assert not sites.duplicated().any()
    ids = pd.read_csv("mceg/evidence/rrSlit_templates.csv").query("method=='coadd'").set_index("file")
    saved = np.load("data/nearMask.npz")
    extra = {str(m):[] for m in sites.order.unique() if str(m) not in saved.files}
    rows = []
    for r,m,s,ref,d,var,geom,_,near in frames(sites.order.unique()):
        if str(m) in extra:
            a = np.array(list(wings(d,var,*geom,near)))
            extra[str(m)].append(a)
        else:
            a = saved[str(m)][r.Index]
        with np.errstate(divide="ignore",invalid="ignore"):
            tr = s[8]/s[1]
        for j,suffix in enumerate((".low",".high")):
            ident = ids.loc[r.file+suffix]
            c = "A" if ident.ratio>1 else "B"
            flux,err = ref[j,:2]
            change = a[j,0]-flux
            ok = (tr>.85)&(tr<1.25)&np.isfinite(change+flux+err)&(flux>4*err)
            for t in sites.loc[sites.order==m,"rest_um"]:
                v = 299792.458*np.log(s[0]/t)+r.bvc-ident["rv"+c]
                core = ok&(abs(v)<6.)
                side = ok&(abs(v)>=30.)&(abs(v)<=50.)
                wide = ok&(abs(v)<=150.)
                row = dict(order=m,target=t,component=c,file=r.file,civil=r.civil,
                           discovery=r.file in DISCOVERY,core=core.sum(),side=side.sum(),
                           invalid=(near[:,abs(v)<6.].sum()>0))
                if core.sum()>=2 and side.sum()>=4 and wide.sum()>=12:
                    scale = np.median(flux[wide])
                    row["delta"] = (change[core].mean()-np.median(change[side]))/scale
                    row["fraction"] = (change[core]/flux[core]).mean()-np.median(change[side]/flux[side])
                rows.append(row)
    assert len(rows)==48*len(sites) and all(len(d)==24 for d in extra.values())
    tab = pd.DataFrame(rows)
    tab.to_csv("slit_survey.csv",index=False,float_format="%.9g")
    np.savez_compressed("wideMask.npz",**extra)


if __name__=="__main__":
    run()
