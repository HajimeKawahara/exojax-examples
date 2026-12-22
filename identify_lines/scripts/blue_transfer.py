"""Compare the blue deficit on identical pixels under two source models."""

import numpy as np
import pandas as pd

from offset_test import C,E,STEP,data,gaussian_filter1d,kernel,orthramp_gaussian,read_order

CHANGES = ["pairs","reverse","weak","strong","omit","high_center","low_center","more_r",
           "no_ch4","HITEMP","ht_pairs","ht_strong","ht_omit"]


def projected(z,use,spin):
    row = z.iloc[0]
    v,tr = z.v.to_numpy(),z.tr.to_numpy()
    k = gaussian_filter1d(kernel(float(spin)),np.hypot(2.,C/(2.35482*row.R))/STEP)/STEP
    x = STEP*(np.arange(len(k))-len(k)//2)
    blue,rest = np.interp(v[:,None]+[25.5,0.],x,k,left=0.,right=0.).T
    support = blue[use]@blue[use]*np.median(np.diff(v))/(k@k)/STEP
    if use.sum()<25 or support<.7:
        return
    y = z.base.to_numpy()/tr.clip(.1)
    err = np.hypot(z.error.to_numpy(),max(.008,1.4826*row.mad))/tr.clip(.1)/row.contrast
    def pad(a,c=0.):
        return np.pad(np.asarray(a)[use],[(0,160-use.sum()),(0,0)][:np.ndim(a)],constant_values=c)
    control = pad(np.column_stack([.5*np.gradient(y,v),.15*(y-1),.1*(1.-tr)]))
    jac = np.column_stack([np.ones_like(v),v/60.,rest])
    for free in (False,True):
        modes = np.column_stack([jac,z.high_center,z.no_ch4]) if free else jac
        # By symmetry the score of each change against the blue profile
        # equals its contribution to the matched score of that profile.
        tests = np.column_stack([blue,z.residual,z[CHANGES]])
        a = orthramp_gaussian(pad(blue),pad(modes),pad(tests),pad(err,1.),gaussian_modes=control)
        q = float(a["q"][0])
        np.testing.assert_allclose(a["score"][0],q,atol=1.e-8)
        if q>.01:
            yield dict(free=free,support=support,q=q,
                       **dict(zip(["area",*CHANGES],np.array(a["score"][1:])/q,strict=True)))


def compare():
    spins = {c:read_order(c,76)[-2] for c in "AB"}
    for label in ("dual","rr","eso"):
        def observations(suffix):
            tag = label+"Blue"+suffix+"76"
            d = data(tag,2.34465)
            fits = pd.read_csv(E/(tag+"_fits.csv"))
            if label=="eso":
                fits = fits.query("method=='dual' and power==0").copy()
                fits["file"] = fits.frame.astype(str)
            else:
                fits = fits[fits.tag.isin(d.tag.unique())]
            keys = ["file","component"]
            d = d.merge(fits[keys+["rv"]],on=keys,validate="m:1")
            d["x"] = d.v+d.rv
            return {k:z.sort_values("x") for k,z in d.groupby(keys)}
        a,b = observations(""),observations("Ref")
        for f,c in sorted(a.keys()&b.keys()):
            left,right = a[f,c],b[f,c]
            # Reconstruct the detector coordinate before matching. The fitted
            # stellar velocity and the usable edges can differ between fits.
            left = left[abs(left.v)<64]
            right = pd.merge_asof(left[["x"]].rename(columns={"x":"match"}),right,
                                  left_on="match",right_on="x",direction="nearest",tolerance=1.e-5)
            assert right.x.notna().all() and right.x.is_unique
            good = ((left.tr.values>=.85)&(right.tr.values>=.85)
                    &(abs(left.v.values)<60)&(abs(right.v.values)<60))
            for name,t in [("local",left),("disk",right)]:
                for r in projected(t,good,spins[c]):
                    yield dict(model=name,component=c,file=f,civil=t.civil.iloc[0],sample=label,**r)


if __name__=="__main__":
    d = pd.DataFrame(compare())
    d.to_csv("blue_transfer.csv",index=False,float_format="%.10g")
