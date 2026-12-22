"""Check the T dwarf wavelength zero point away from the NH3 pair."""

import numpy as np
import pandas as pd

from cold_pair import C,E,SITE,atmosphere,column,fit,inputs,library,test


def measure():
    meta,centers,data = inputs()
    rv = pd.read_csv(E/"cold_register.csv").query("template=='no_nh3' and chip==-1").iloc[0]
    b = pd.read_csv(E/"coldJoin.csv")
    keys = ["h2o_ppm","ch4_ppm","nh3_ppm"]
    ref = b.drop_duplicates(["chip",*keys]).pivot(index=keys,columns="chip",values="rms")
    assert ref.idxmin()[7]==ref.idxmin()[8]
    water,ch4,nh3 = ref.idxmin()[7]
    cols = [column(m) for m in (82,81)]
    models = {n:library(cols,rv.spin,water,ch4,n) for n in (0,nh3,10.)}
    for i,(x,y,e) in data.items():
        u,z = atmosphere(x[0],x[-1])
        s = np.exp(x/C),None,None,y,e**2
        ctrl = np.isfinite(y+e)&(e>0)&(y>0)&(y<2.*np.nanpercentile(y,80))
        for t in centers:
            ctrl &= abs(x+rv.bvc-rv.rv-C*np.log(t))>150.
        for shift in range(-12,13,3):
            sky = u,np.stack([np.interp(u-shift,u,a) for a in z])
            for n,model in models.items():
                d = fit(s,rv.bvc,rv.rv,sky,model,centers,rv.power,guard=130.)
                assert ctrl.sum()>900
                error = (d["resid"]/d["error"])[ctrl]
                info = dict(chip=i,nh3_ppm=n,center=shift,offset=shift+d["info"]["sky"],
                            loss=np.mean(np.hypot(1.,error)-1.),controls_all=ctrl.sum(),**d["info"])
                if i==8:
                    _,r = test(d,info,SITE,["old","drop","omit"])
                    yield from r
                else:
                    yield info
            print(i,shift,flush=True)


if __name__=="__main__":
    d = pd.DataFrame(measure())
    q = d.drop_duplicates(["chip","nh3_ppm","center"])
    assert len(q)==54 and np.isfinite(q.loss).all()
    print(q.loc[q.groupby(["chip","nh3_ppm"]).loss.idxmin(),["chip","nh3_ppm","offset","loss","rv"]])
    d.to_csv("cold_offset.csv",index=False,float_format="%.10g")
