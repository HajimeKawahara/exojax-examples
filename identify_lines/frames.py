"""Predict unseen nights in the stellar, terrestrial and extraction sample frames."""

from zipfile import ZipFile
import warnings

import numpy as np
import pandas as pd

from check_atlas import C,read_order
from epochs import exposures
from profiles import control

OVERLAP = [(77,2.29393),(82,2.18466),(100,1.78081),(118,1.51877)]
CHECKS = [(118,1.52085),(114,1.56890),(100,1.78675),(85,2.08698)]


def native(spectra,c,m,centers):
    w,_,_,base,good,_,rv = read_order(c,m)
    keep = good & (w>w[0]+.001)&(w<w[-1]-.001)
    for t in centers:
        keep &= abs(C*np.log(w/t)-rv)>100
    col = 1 if c=="A" else 3
    flux,err = spectra[:,:,col:col+2].transpose(2,0,1)
    residual = np.full_like(flux,np.nan)
    for i,x in enumerate(spectra[:,:,0]):
        valid = np.isfinite(flux[i]+err[i])&(err[i]>0)&(err[i]<.25)&(x>=w[0])&(x<=w[-1])
        off = valid & (np.interp(x,w,keep.astype(float))==1.)
        if off.sum()<100:
            continue
        f = np.interp(x,w,base)
        pred,_ = control(x,flux[i],np.hypot(err[i],.02),f,off)
        scale = np.median(pred[off]/f[off])
        residual[i,valid] = (flux[i,valid]-pred[valid])/scale
    return rv,flux,err,residual


def compare(coordinates,y,bvc,day):
    # Hold out groups of adjacent barycentric velocities, keeping nights intact.
    nights = sorted(np.unique(day),key=lambda n:bvc[day==n].mean())
    for name,x in coordinates.items():
        pred = np.full_like(y,np.nan)
        for split in np.array_split(nights,5):
            test = np.isin(day,split)
            templates = []
            for night in nights:
                if night in split:
                    continue
                # Interpolate only the predictor, leaving all validation pixels intact.
                profiles = [np.interp(x[test],x[i],y[i],left=np.nan,right=np.nan)
                            for i in np.where(day==night)[0]]
                templates.append(np.nanmedian(profiles,axis=0))
            pred[test] = np.nanmedian(templates,axis=0)
        yield name,pred


def window(spectra,bvc,day,c,m,t,calibrated):
    rv,flux,err,r = calibrated
    v = C*np.log(spectra[:,:,0]/t)-C*np.log1p(rv/C)
    ix = np.flatnonzero((abs(v)<100).any(axis=0))
    v,y = v[:,ix],r[:,ix]
    pixel = np.broadcast_to(ix,v.shape)
    earth = v-C*np.log1p(bvc[:,None]/C)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore","All-NaN slice encountered")
        predictions = dict(compare(dict(star=v,earth=earth,pixel=pixel),y,bvc,day))
    ok = (abs(v)<=35)&np.isfinite(y+sum(predictions.values()))
    keys = dict(component=c,order=m,target=t)
    detail = dict(v=v,earth=earth,pixel=pixel,flux=flux[:,ix],err=err[:,ix],residual=y,ok=ok)
    detail.update({k+"_pred":x for k,x in predictions.items()})
    scores = []
    for night in np.unique(day):
        mask = ok & (day[:,None]==night)
        if mask.sum()<8:
            continue
        row = dict(**keys,day=night,bvc=bvc[day==night].mean(),pixels=mask.sum())
        for name,pred in dict(zero=np.zeros_like(y),**predictions).items():
            d = abs(y[mask]-pred[mask])
            row[name] = d.mean()
            row[name+"_capped"] = np.minimum(d,.15).mean()
        scores.append(row)
    return scores,detail


if __name__=="__main__":
    tests = pd.read_csv("mceg/evidence/open.csv")
    pairs = list(zip(tests.order,tests.target))+OVERLAP+CHECKS
    centers = pd.read_csv("table4.csv").rest_um
    scores,profiles = [],{}
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        for m in sorted({o for o,t in pairs}):
            spectra,bvc,day = exposures(archive,m)
            for c in "AB":
                calibrated = native(spectra,c,m,centers)
                for order,t in pairs:
                    if m!=order:
                        continue
                    rows,detail = window(spectra,bvc,day,c,m,t,calibrated)
                    scores.extend(rows)
                    for k,value in detail.items():
                        profiles[f"{c}{m}_{t}_{k}"] = value
            print(m,len(scores),flush=True)
    np.savez_compressed("native.npz",bvc=bvc,day=day,**profiles)
    d = pd.DataFrame(scores)
    d.to_csv("frame_nights.csv",index=False,float_format="%.8g")
    keys = ["order","target","component"]
    names = ["zero","star","earth","pixel"]
    averages = d.groupby(keys)[names+[k+"_capped" for k in names]].mean()
    averages["nights"] = d.groupby(keys).size()
    averages["stellar_wins"] = (d.star<d.earth).groupby([d[k] for k in keys]).sum()
    averages.to_csv("frames.csv",float_format="%.9g")
