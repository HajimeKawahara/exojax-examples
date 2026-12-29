"""Verify the Fig. 2 radius ratios and reproduce the published-bin comparison."""
import json
import os
from pathlib import Path

import numpy as np
from astropy.table import Table

out = Path(os.environ["MCEG_RESULT"])
root = out.parent.parent
t = Table.read(root/"publicG/comparison.ecsv")
w,h,r,s = np.loadtxt(root/"publicG/sing.csv",delimiter=",",skiprows=1).T
g = dict(np.load("work/split/train.npz"))
y = np.load(root/"score/released.npy")
a = np.load(root/"calibrated/calibration.npz")
for x,k in [(w,"center"),(w-h,"lower"),(w+h,"upper"),(r**2,"depth"),(2*r*s,"error")]:
    np.testing.assert_array_equal(x,t[k])

d = np.asarray(t["detector"]=="NRS2",int)
b = np.maximum(0.,np.minimum((w+h)[:,None],g["hi"])-np.maximum((w-h)[:,None],g["lo"]))
b *= d[:,None]==g["d"]
coverage = b.sum(1)/(2*h)
strict = coverage>=.99
np.testing.assert_array_equal(strict,t["compared"])
np.testing.assert_allclose(coverage,t["coverage"],atol=1.e-11)
np.testing.assert_array_equal(np.flatnonzero(coverage>0.),g["bin_index"])
b = b[strict]/b[strict].sum(1)[:,None]
np.testing.assert_allclose(b,g["b"][g["coverage"]>=.99],atol=1.e-11)
delta = b@y-1.e6*r[strict]**2
np.testing.assert_allclose(delta,t["difference_ppm"][strict],atol=1.e-7)
j = np.argmin(abs(w-a["missing_wave"][(a["missing_col"]==676)&(a["missing_d"]==0)].item()))
report = dict(median_resolving_power=np.median(.5*w/h),methane_gap=dict(center=w[j],
              coverage=coverage[j],sing_depth_ppm=r[j]**2*1.e6,sing_error_ppm=2.e6*r[j]*s[j]))
for arm in (0,1):
    use = strict&(d==arm)
    z = delta[d[strict]==arm]
    report["NRS"+str(arm+1)] = dict(n=len(z),mean_ppm=z.mean(),sd_ppm=z.std(),median_ppm=np.median(z),
            sing_median_error_ppm=np.median(2.e6*r[use]*s[use]))
print(report)
np.savez(out.with_name("public.npz"),wave=w,width=2.*h,radius=r,sigma=s,detector=d,strict=strict,delta=delta)
out.with_name("offsets.json").write_text(json.dumps(report,indent=2))
out.write_text(json.dumps(dict(summary="Fig. 2 verified. The two reductions share photons. Compare separate fits.",
    metrics={key:dict(value=report[key]["mean_ppm"],unit="ppm") for key in ("NRS1","NRS2")})))
