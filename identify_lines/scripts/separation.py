"""Measure the para line relative to its ortho neighbor in narrow CRIRES+ spectra."""

from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from catalog import BASE, partition, strengths, water
from check_atlas import C
from dwarfs import spectra
from stellar import registry
from telluric import V, VMR, parameters, tau

E = Path("mceg/evidence")
TARGET = 1.78675


def pairs():
    d = pd.read_csv(E/"neighbor_lines.csv")
    para,ortho = d[d.target==TARGET].itertuples()
    yield ortho.u,para.u,ortho.proposed,para.proposed
    # Controls depend on the catalogue alone. Use both orientations.
    for b in (55,56,57):
        x = water(b,1.e-26)
        x["hot"] = 1.e22*strengths(2600.,x.A.values,x.g.values,x.nu.values,x.el.values,
                                  partition(BASE))
        x["center"] = x.nu+(x.du-x.dl).where((x.degree>=2)&(x.error<.01),0.)
        x = x[x.hot>.01]
        v = C*np.log(1.e4/x.center.values)
        q = np.where((x.degree>=8)&(x.error<=.002)&(x.hot>=.55)&(x.el>1500)
                     &(abs(v-C*np.log(TARGET))>50))[0]
        s = x.hot.values
        q = np.array([i for i in q if s[(abs(v-v[i])<6)&(abs(v-v[i])>.25)].max(initial=0)
                      <.35*s[i]],dtype=int)
        for i in q:
            near = abs(v[q]-v[i])
            for j in q[(near>8)&(near<=16)&(s[q]<s[i]*.85)&(s[q]>s[i]*.1)]:
                yield x.u.iloc[i],x.u.iloc[j],x.center.iloc[i],x.center.iloc[j]


def measure(v,y,sep,mode):
    # The offset between the two centers is free over +/- 4 km/s.
    def model(p):
        level,tilt,a,b,rv,offset,w1,w2 = p
        if mode=="shared":
            w2 = w1
        return (level+tilt*(v-sep/2)/12-a*np.exp(-.5*((v-rv)/w1)**2)
                -b*np.exp(-.5*((v-rv-sep-offset)/w2)**2))
    p0 = [1.,0.,.25,.12,0.,0.,2.5,2.5]
    fit = least_squares(lambda p:model(p)-y,p0,
                        bounds=([.5,-.4,0,0,-4,-4,1,1],[2,.4,1,1,4,4,7,7]))
    _,_,a,b,rv,offset,w1,w2 = fit.x
    if mode=="shared":
        w2 = w1
    rms = np.sqrt(np.mean(fit.fun**2))
    good = (fit.success and min(a,b)>.04 and min(a,b)>3*rms and abs(rv)<3.9
            and abs(offset)<3.9 and 1.05<min(w1,w2)<=max(w1,w2)<sep/2.5)
    return dict(a=a,b=b,rv=rv,offset=offset,w1=w1,w2=w2,rms=rms,good=good)


def run(sources):
    params = [parameters(k,np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    controls = list(pairs())
    for source in sources:
        reg = pd.read_csv(E/(registry(source)+".csv"))
        stats = pd.read_csv(E/f"{source}_fits.csv").merge(reg[["filename","rv"]],on="filename")
        for name,rows in stats[stats.success].groupby("filename"):
            if TARGET not in rows.target.values:
                continue
            path = Path("data")/name
            blur = C/fits.getval(path,"SPEC_RES")/2.35482/.5
            for chip,x,y,e,star in spectra(path):
                local = rows[rows.chip==chip]
                if local.empty:
                    continue
                for i,j,ref,line in controls:
                    t = 1.e4/ref
                    cal = local.loc[abs(local.target-t).idxmin()]
                    center = C*np.log(t)+cal.rv+cal.rv_shift
                    if not x[0]+25<center<x[-1]-25:
                        continue
                    diff = C*np.log(ref/line)
                    sep = abs(diff)
                    vel = (x-center)*np.sign(diff)
                    u = (vel>-7)&(vel<sep+7)&np.isfinite(y+e)&(y>0)&(e>0)
                    if u.sum()<19:
                        continue
                    op = [tau(np.exp(center/C),p) for p in params]
                    sky = np.exp(-cal.wet*op[0]-cal.dry*np.sum(op[1:],axis=0))
                    trans = np.interp(x[u]-center-cal.sky,V,gaussian_filter1d(sky,blur))
                    ok = trans>.9
                    v = vel[u][ok]
                    if len(v)<19 or any((abs(v-z)<3).sum()<5 for z in [0,sep]):
                        continue
                    for mode in ("shared","separate","uncorrected"):
                        flux = y[u] if mode=="uncorrected" else y[u]/trans
                        r = measure(v,flux[ok]/np.quantile(flux[ok],.9),sep,mode)
                        delta = line*np.expm1(-np.sign(diff)*r["offset"]/C)
                        yield dict(star=star,filename=name,u=j,neighbor=i,nu=line,reference=ref,
                                   separation=sep,mode=mode,n=len(v),delta=delta,**r)


if __name__=="__main__":
    d = pd.DataFrame(run(["stellarH","stellarExtra","stellarOther"]))
    d.to_csv("separation.csv",index=False,float_format="%.12g")
    print(d[d.u==289313][["star","mode","delta","rv","offset","good"]])
    print(d[d.good&(d.u!=289313)].groupby("mode").offset.describe())
