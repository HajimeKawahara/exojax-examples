"""Compare the shape and temperature dependence of high-energy methane absorption."""

import sys

import numpy as np
import pandas as pd


def contrast(v,z):
    # Average over 10 km/s at the two strong HITEMP lines and two sidebands.
    def mean(c):
        return z[abs(v-c)<5].mean()
    return mean(22.5)-.5*(mean(8.5)+mean(36.5))


def check(label):
    d = pd.read_csv("mceg/evidence/"+label+"_profiles.csv")
    for (vmr,degree),a in d.groupby(["vmr","degree"]):
        cold = a[a.nominal==297].sort_values("v")
        for t,g in a[abs(a.v)<50].groupby("nominal"):
            v = g.v.to_numpy()
            for sub in ([False,True] if t>297 else [False]):
                def series(k):
                    x = g[k].to_numpy()
                    return x-np.interp(v,cold.v,cold[k]) if sub else x
                y = series("observed")-series("low")
                x = series("high")
                for order in (0,1,2):
                    U = np.polynomial.legendre.legvander(v/50.,order)
                    def project(z):
                        return z-U@np.linalg.lstsq(U,z,rcond=None)[0]
                    h,r = project(x),project(y)
                    def rms(z):
                        return np.mean(z*z)**.5
                    yield dict(dataset=label,vmr=vmr,temp=t,degree=degree,subtract_297=sub,
                               order=order,data=contrast(v,y),model=contrast(v,x),
                               high_rms=rms(h),factor=(h@r)/(h@h),omit=rms(r),full=rms(r-h))


if __name__=="__main__":
    name,*labels = sys.argv[1:]
    out = pd.DataFrame(row for label in labels for row in check(label))
    assert len(out)==84*len(labels) and np.isfinite(out.factor).all()
    out.to_csv(name+".csv",index=False,float_format="%.10g")
