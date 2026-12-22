"""Transfer the offsets measured in other L dwarfs to masked A/B extractions."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from analog_velocity import STEP,kernel
from check_atlas import C,read_order
from exojax.utils.information import orthramp_gaussian

E = Path("mceg/evidence")
SAMPLES = {83: ("dualHotNH83","rowCut83","nearMask83","rrHotNH83","esoHotNH83"),
           110: ("dualCellMask","rowFit110","nearMask110","rrCellMask")}


def data(name,target):
    fits,points = [pd.read_csv(E/f"{name}_{key}.csv") for key in ("fits","profiles")]
    points = points[points.target==target]
    if name.startswith("eso"):
        keys = ["frame","chip","component","method","power"]
        points = points.query("method=='dual' and power==0").copy()
        points["file"] = points.frame.astype(str)
        points["civil"] = 0
        points["tag"] = "CRIRES+"
    else:
        keys = ["file","tag","component"]
        points = points.query("tag in ['rrSlit','rrMarch','rrOuter']")
        points = points[~points.civil.isin([20180428,20180506])]
    return points.merge(fits[keys+["mad","contrast"]],on=keys,validate="m:1")


def check(z,spin,peak):
    row = z.iloc[0]
    v = z.v.to_numpy()
    assert np.all(np.diff(v)>0)
    use = (abs(v)<60)&(z.tr.to_numpy()>=.85)
    if use.sum()<25:
        return
    def pad(a,c=0.):
        return np.pad(np.asarray(a)[use],[(0,160-use.sum()),(0,0)][:np.ndim(a)],constant_values=c)
    k = gaussian_filter1d(kernel(float(spin)),np.hypot(2.,C/(2.35482*row.R))/STEP)/STEP
    x = STEP*(np.arange(len(k))-len(k)//2)
    g = np.interp(v[:,None]-[peak,0.,-peak],x,k,left=0.,right=0.)
    tr = z.tr.to_numpy()
    y = z.base.to_numpy()/tr.clip(.1)
    err = np.hypot(z.error.to_numpy(),max(.008,1.4826*row.mad))/tr.clip(.1)/row.contrast
    ctrl = np.column_stack([.5*np.gradient(y,v),.15*(y-1),.1*(1.-tr)])
    modes = np.column_stack([np.ones(len(v)),v/60.])
    for cond in [False,True]:
        jac = np.column_stack([modes,g[:,1]]) if cond else modes
        a = orthramp_gaussian(pad(z.residual),pad(jac),pad(g),pad(err,1.),gaussian_modes=pad(ctrl))
        for i,location in enumerate(["peak","rest","mirror"]):
            if cond and location=="rest":
                continue
            support = (g[use,i]@g[use,i])*np.median(np.diff(v))/(k@k)/STEP
            q,h = float(a["q"][i]),float(a["score"][i])
            if support<.7 or q<.01:
                continue
            out = dict(file=row.file,tag=row.tag,component=row.component,civil=row.civil,
                       conditional=cond,location=location,pixels=use.sum(),support=support,
                       area=h/q,q=q,score=h)
            # Predict how much of this residual a fixed blend change would remove.
            for key in ["no_ch4","no_eight","more_eight","no_highj","more_highj","HITEMP","cell"]:
                if key in z:
                    p = orthramp_gaussian(pad(z[key]),pad(jac),pad(g),pad(err,1.),gaussian_modes=pad(ctrl))
                    out[key] = float(p["score"][i])/q
            yield out


if __name__=="__main__":
    peaks = pd.read_csv(E/"shared_peaks.csv").dropna(subset="p_search")
    rows = []
    for m,t in [(83,2.14736),(110,1.62739)]:
        peak, = peaks.loc[(peaks.order==m)&(peaks.target==t),"v"]
        spins = {c:read_order(c,m)[-2] for c in "AB"}
        for name in SAMPLES[m]:
            d = data(name,t)
            assert len(d)
            for (_,c),z in d.groupby(["file","component"]):
                for r in check(z.sort_values("v"),spins[c],peak):
                    rows.append(dict(order=m,target=t,offset=peak,sample=name,**r))
    out = pd.DataFrame(rows)
    assert set(out["sample"])==set(sum(SAMPLES.values(),()))
    out.to_csv("offset_test.csv",index=False,float_format="%.9g")
