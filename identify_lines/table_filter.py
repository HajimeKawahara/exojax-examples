"""Check the sign after instrumental and rotational filtering on the released grid."""

import numpy as np
import pandas as pd

from profiles import C,convolve_rigid_rotation,fwhm,read_order


def filter_order(component,m,d):
    w,y,_,model,good,_,rv = read_order(component,m)
    v = C*np.log(w)
    step = np.gradient(v)
    residual = np.where(good,y-model,0.)
    x = np.linspace(-90,90,721)
    spin = 13.9 if component=="A" else 24.9
    # Use the two ends of the order to interpolate the local IP.
    def kernel(wave):
        p = np.exp(-4.*np.log(2.)*(x/fwhm(wave))**2)
        k = np.asarray(convolve_rigid_rotation(p,x,spin))
        return k/np.trapezoid(k,x)
    left,right = kernel(w[0]),kernel(w[-1])
    radius = int(np.ceil(75./step.min()))
    pixels = np.arange(len(w))
    j = pixels[:,None]+np.arange(-radius,radius+1)
    valid = (j>=0)&(j<len(w))
    j = np.clip(j,0,len(w)-1)
    z = v[j]-v[:,None]
    a = ((w-w[0])/np.ptp(w))[:,None]
    weight = ((1.-a)*np.interp(z,x,left)+a*np.interp(z,x,right))*step[j]*valid*good[j]
    coverage = weight.sum(axis=1)
    signal = (weight*residual[j]).sum(axis=1)
    avg = signal/np.maximum(coverage,1.e-8)
    controls = good&(coverage>.9)
    assert controls.sum()>100
    power = avg[controls]**2
    for r in d.itertuples():
        for frame,shift in [("fit",rv),("zero",0.)]:
            vel = v-C*np.log(r.rest_um*(1.+shift/C))
            i = np.argmin(abs(vel))
            use = (abs(vel)<=30.)&good&(coverage>=.5)
            q = dict(region=r.region,order=m,rest_um=r.rest_um,component=component,
                     flag=getattr(r,component),shape=r.shape,frame=frame,rv=shift,
                     offset=vel[i],coverage=coverage[i],center=avg[i],raw=signal[i],
                     point=good[i],rank=np.mean(power<avg[i]**2),
                     squared_z=(avg[i]**2-power.mean())/power.std(),controls=len(power))
            if use.any():
                idx = np.flatnonzero(use)
                k = idx[np.argmax(abs(avg[idx]))]
                q.update(peak=avg[k],velocity=vel[k],low=avg[idx].min(),high=avg[idx].max())
            yield q


if __name__=="__main__":
    d = pd.read_csv("mceg/evidence/table_audit.csv")
    z = pd.DataFrame([row for m,g in d.groupby("order") for c in "AB"
                      for row in filter_order(c,m,g)])
    z.loc[z.coverage<.5,["rank","squared_z","center"]] = np.nan
    z.to_csv("table_filter.csv",index=False,float_format="%.9g")
    a = z.query("flag=='Y' and shape!='paired' and coverage>=.5").copy()
    a["agrees"] = (a.center>0)==(a["shape"]=="emission")
    print(a.groupby(["component","frame"]).agrees.agg(["size","sum"]))
    print(a.query("frame=='fit' and not agrees")[["region","component","center","peak","coverage"]])
