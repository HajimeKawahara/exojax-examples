"""Test the laboratory pair in a T dwarf using two K detector segments."""

import sys

import numpy as np
import pandas as pd

from ammonia_transfer import SITE,UPPER,family
from cold_velocity import C,Column,atmosphere,grid,inputs,kernel
from rr_science import E,fit,test
from trace_opacity import absorption


def column(m):
    o = Column(dict(np.load(f"data/t6Gas{m}.npz")))
    a = family()
    pair = a[a.u.isin(UPPER[:2])&a.l.isin([1283034,1849838])]
    assert len(pair)==2
    old = pair.assign(nu=pair.old,el=pair.old_el)
    o.now = 1.e-6*absorption(o,"NH3",pair)
    o.past = 1.e-6*absorption(o,"NH3",old)
    return o


def library(cols,spin,water,ch4,nh3):
    def bank(o):
        b = o.bg
        total = b["cia"]+b["cloud"]/100.+water*1.e-6*b["h2o"]+ch4*b["ch4"]+nh3*b["current"]
        def emit(z):
            assert z.min()>-1.e-6
            return np.convolve(o.emit(z.clip(0.))[::-1],kernel(spin),"same")
        f = emit(total)
        changes = dict(methane=.25*ch4*b["ch4"],water=.25*water*1.e-6*b["h2o"],
                       nh3=.5*nh3*b["current"],old=nh3*(o.past-o.now),
                       drop=-nh3*o.now,omit=-nh3*b["current"])
        return grid(o),f,{k:emit(total+z)-f for k,z in changes.items()}
    a,b = map(bank,cols)
    # Keep the join outside the fit window and well inside both convolutions.
    mid = C*np.log(SITE)-90.
    i,j = a[0]<mid,b[0]>=mid
    assert min(a[0][-1]-mid,mid-b[0][0])>90.
    h = np.r_[a[0][i],b[0][j]]
    join = lambda x,y:np.r_[x[i],y[j]]
    f = join(a[1],b[1])
    scale = np.median(f[h<C*np.log(2.187)])
    return h,f/scale,{k:join(a[2][k],b[2][k])/scale for k in a[2]}


def evaluate():
    meta,centers,data = inputs()
    reg = pd.read_csv(E/"cold_register.csv").query("template=='no_nh3'")
    assert np.ptp(reg.rv)<1. and reg.spin.nunique()==1
    r = reg[reg.chip==-1].iloc[0]
    cols = [column(m) for m in [82,81]]
    sky = {i:atmosphere(x[0],x[-1]) for i,(x,y,e) in data.items()}
    for water in (500.,1000.):
        for ch4 in (120.,250.,500.):
            for nh3 in (0.,3.,10.,30.,60.):
                model = library(cols,r.spin,water,ch4,nh3)
                for i,(x,y,e) in data.items():
                    s = np.exp(x/C),None,None,y,e**2
                    d = fit(s,r.bvc,r.rv,sky[i],model,centers,r.power,guard=130.)
                    u = d["train"]&(d["tr"]>.9)
                    z = d["resid"][u]/d["error"][u]
                    info = dict(chip=i,h2o_ppm=water,ch4_ppm=ch4,nh3_ppm=nh3,**d["info"],
                                rms=np.sqrt(np.mean(z.clip(-5.,5.)**2)),n=u.sum())
                    if i==8:
                        assert not np.any(d["train"]&(abs(d["x"]-C*np.log(SITE))<=100.))
                        _,rows = test(d,info,SITE,["old","drop","omit"])
                        yield from rows
                    else:
                        yield info
                print(water,ch4,nh3,flush=True)


if __name__=="__main__":
    name, = sys.argv[1:]
    d = pd.DataFrame(evaluate())
    keys = ["chip","h2o_ppm","ch4_ppm","nh3_ppm"]
    assert d.drop_duplicates(keys).shape[0]==60
    d.to_csv(name+".csv",index=False,float_format="%.10g")
