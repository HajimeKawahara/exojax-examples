"""Estimate the NH3 catalogue in the published T6 models and test the update."""

import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ammonia import replace
from blends import opacity
from exojax.rt.emis import ArtEmisPure
from exojax.utils.information import orthramp
from opacity import G,MMW,background
from t6 import C,Order,calibrate,velocity
from trace_opacity import read,absorption

VERSIONS = ("initial","old","current")


def make(m,tag):
    # Use the Luhman A grid to keep the wings and line blocks identical.
    bg = background(m,"A",1050.)
    o = Column(bg)
    bg["ch4"] = 1.e-6*opacity(o,"CH4")
    state = dict(np.load("data/coyute.npz"))
    d = read("NH3",o.grid)
    for name in VERSIONS:
        bg[name] = 1.e-6*absorption(o,"NH3",replace(d,state,name))
        print(m,name,bg[name].max(),flush=True)
    np.savez_compressed(tag+".npz",**bg)


class Column(Order):
    def __init__(self,bg):
        self.grid,self.bg = bg["grid"],bg
        self.art = ArtEmisPure(.003,40.,len(bg["temp"]),nu_grid=self.grid,nstream=4)
        self.units = np.asarray(self.art.opacity_profile_xs(np.ones((24,1)),np.ones(24),MMW,G))
        self.tau = bg["cia"]

    def spectrum(self,x,name):
        a,b,p,q,r = np.exp(x[:5])*[5.e-4,3.e-4,10.,250.,10.]
        z = self.bg
        return self.emit(a*z["h2o"]+b*z["co"]+z["cia"]+z["cloud"]/p**2+q*z["ch4"]+r*z[name])


def calibrate_model(o,bobcat,centers,version):
    v = C*np.log(o.grid)
    w = 1.e4/o.grid
    y = np.log(np.interp(w,*bobcat))
    keep = (v>v.min()+85)&(v<v.max()-85)
    for t in centers:
        keep &= abs(C*np.log(w/t))>100.
    x = (v-v.mean())/np.ptp(v)
    def loss(p):
        flux = np.log(o.spectrum(p,version))
        pred = np.interp(v+p[5],v,flux)+p[6]+p[7]*x+p[8]*x*x
        return np.r_[(y-pred)[keep]/.05,p[:5]/1.5,p[5]/.5,p[7:]/.5]
    start = np.zeros(9)
    start[6] = np.median(y-np.log(o.spectrum(start,version)))
    lower = np.r_[[-2.5]*3,-5.,-5.,-2.,-60.,-2.,-2.]
    upper = np.r_[[2.5]*3,np.log(700./250.),np.log(15.),2.,60.,2.,2.]
    result = least_squares(loss,start,bounds=(lower,upper),loss="soft_l1",ftol=1.e-6)
    assert result.success,result.message
    p = result.x
    a,b,pc,ch4,nh3 = np.exp(p[:5])*[500.,300.,10.,250.,10.]
    r = result.fun[:-8]*.05
    row = dict(controls=len(r),rms=np.std(r),mad=np.median(abs(r)),dv=p[5],water=a,co=b,
               pc=pc,ch4=ch4,nh3=nh3)
    return p,row


def compare(o,t,data,fit,change):
    good,ref,r,sigma,whiten,diag,response = fit
    v = velocity(data[0],t,diag["rv"])
    core = good&(abs(v)<=50.)
    if core.sum()<12:
        return dict(pixels=core.sum()),None
    h = response(o,change)
    tr = whiten(core)
    y,g = tr(r),tr(h)
    modes = np.column_stack([ref,ref*v/50,np.gradient(ref,v)])
    z = orthramp(y,tr(modes),g[:,None],np.ones(len(g)))
    q,score = float(z["q"][0]),float(z["score"][0])
    center = core&(abs(v)<=6.)
    row = dict(pixels=core.sum(),central=center.sum(),fixed=g@(2*y-g),projected=2*score-q,
               norm=np.sqrt(q),amplitude=float(z["amplitude"][0]))
    if center.any():
        row.update(residual=r[center].mean(),change=h[center].mean())
    profile = pd.DataFrame(dict(v=v[core],y=data[1,core],ref=ref[core],sigma=sigma[core],
                                delta=h[core]))
    return row,profile


def test(m,tag):
    targets = pd.read_csv("mceg/evidence/open.csv")
    sites = list(targets[targets.order==m].target)
    if m==82:
        sites.append(2.18466)
    centers = pd.read_csv("table4.csv").rest_um.values
    o = Column(dict(np.load(f"data/t6Gas{m}.npz")))
    rows,checks,samples = [],[],[]
    with ZipFile("data/tannock.zip") as z:
        file, = [n for n in z.namelist() if n.endswith(f"order_{m:03}.txt")]
        data = np.loadtxt(z.open(file),delimiter=",",unpack=True)
        for t0 in [1000,1100]:
            bobcat = np.loadtxt(z.open(f"Bobcat_Alternate_A_Model_teff{t0}logg5.txt"))[::-1].T
            fit = calibrate(data,bobcat,centers)
            for name in VERSIONS:
                key = dict(order=m,teff=t0,version=name)
                p,row = calibrate_model(o,bobcat,centers,name)
                rows.append(dict(**key,**row))
                print(key,row,flush=True)
                if name=="current":
                    continue
                change = o.spectrum(p,"current")/o.spectrum(p,name)-1.
                for t in sites:
                    q,profile = compare(o,t,data,fit,change)
                    checks.append(dict(**key,target=t,**q))
                    if profile is not None:
                        samples.append(profile.assign(**key,target=t))
    for label,d in [("calibration",pd.DataFrame(rows)),("scores",pd.DataFrame(checks)),
                    ("profiles",pd.concat(samples))]:
        d.to_csv(tag+"_"+label+".csv",index=False,float_format="%.11g")


if __name__=="__main__":
    task,m,tag = sys.argv[1:]
    (make if task=="opacity" else test)(int(m),tag)
