"""Check 351571 on the T6 data, including a CH4 list change at the H site."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from t6 import WaterPatch
from t6_blends import Column, background, calibrate, changes, compare, depth, full, opacity, source, train

LEVEL = 351571
OFFSETS = dict(unchanged=0.,proposal=-.24,reverse=.24,atlas=-.16,column=-.32)


def blended():
    z = background(103,"A",1050.)
    o = Column(z)
    o.m = 103
    z["ch4"] = 1.e-6*opacity(o,"CH4")
    z["current"] = full(o,"NH3")
    sulfur = 25.*depth(o,None)
    z["cia"] += sulfur
    return o,sulfur,full(o,"CH4"),source(o)


def run():
    a = pd.concat([pd.read_csv(f"mceg/evidence/upper{m}_sites.csv") for m in (72,86,103,117)])
    centers = np.r_[pd.read_csv("table4.csv").rest_um,a.center]
    with ZipFile("data/tannock.zip") as z:
        for r in a.itertuples():
            m,t = r.order,r.center
            file, = [f for f in z.namelist() if f.endswith(f"order_{m:03}.txt")]
            data = np.loadtxt(z.open(file),delimiter=",",unpack=True)
            if m==103:
                o,sulfur,mm,model = blended()
            else:
                patch = WaterPatch(t)
                assert ((patch.lines.u==LEVEL)&(patch.lines.l==r.l)).sum()==1
            for teff in (1000,1100):
                b = np.loadtxt(z.open(f"Bobcat_Alternate_A_Model_teff{teff}logg5.txt"))[::-1].T
                fit = calibrate(data,b,centers)
                if m==103:
                    row,_ = train(o,teff,b,centers,"current",model)
                    print(m,teff,row,flush=True)
                for label,delta in OFFSETS.items():
                    levels = {LEVEL:delta,r.l:r.dl}
                    if m==103:
                        response = changes(o,row,sulfur,mm,levels)
                        pairs = [("HITEMP",o,response["water"]),("MM",o,response["joint"])]
                    else:
                        pairs = [("patch",patch,patch.level_response(levels))]
                    for model_name,star,d in pairs:
                        score,_ = compare(star,t,data,fit,d)
                        yield dict(order=m,target=t,l=r.l,teff=teff,baseline=model_name,
                                   variant=label,delta=delta,**score)
            print(m,t,flush=True)


if __name__=="__main__":
    pd.DataFrame(run()).to_csv("companion_t6.csv",index=False,float_format="%.10g")
