"""Locate sky emission in the 2018 slit and compare three extractions."""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from check_atlas import C
from lab_transfer import E


def fit(x,y):
    p = np.isfinite(x+y)&(abs(x)<26.)
    if p.sum()<12:
        return {}
    a,b = x[p],y[p]
    def error(z):
        center,sigma,height,base,slope = z
        return base+slope*a+height*np.exp(-.5*((a-center)/sigma)**2)-b
    level = np.median(b)
    noise = np.maximum(.5,1.4826*np.median(abs(b[abs(a)>14]-level)))
    z = least_squares(error,[0.,4.,b.max()-level,level,0.],loss="soft_l1",f_scale=noise,
                        bounds=([-9.,1.8,0.,-np.inf,-np.inf],[9.,10.,np.inf,np.inf,np.inf]))
    center,sigma,height = z.x[:3]
    return dict(offset=center,sigma=sigma,height=height,noise=noise,bounds=z.active_mask.any())


def main():
    sky = pd.read_csv(E/"rrSlit_sky.csv")
    obs = pd.read_csv(E/"rrSpring_archive.csv").set_index("file")
    oh = np.loadtxt("data/rousselot.dat")
    fits,rows = [],[]
    for m,g in sky.groupby("order"):
        t, = g.target.unique()
        dbl = oh[(abs(C*np.log(oh[:,0]/(t*1.e4)))<80)&(oh[:,1]>800)]
        assert len(dbl)==2
        mid = np.average(dbl[:,0],weights=dbl[:,1])*1.e-4
        for f,h in g.groupby("file"):
            x = C*np.log(h.wave.values/mid)
            y = np.where(h.support>=10,h.sky,np.nan)
            fits.append(dict(file=f,civil=obs.at[f,"civil"],order=m,target=t,lambda1=dbl[0,0],
                             lambda2=dbl[1,0],**fit(x,y)))
        combined = "rrFlux118" if m==118 else "rrSeam"+str(m)
        for name in (combined,"dual"+str(m)):
            s = pd.read_csv(E/(name+"_profiles.csv"))
            r = pd.read_csv(E/(name+"_fits.csv")).set_index(["tag","file"])
            s = s[s.tag.isin(["rrSpring","rrSlit","rrPin"])]
            for (tag,f),d in s.groupby(["tag","file"]):
                orig = f if tag=="rrSpring" else f.rsplit(".",1)[0]
                line = C*np.log(mid/t)+obs.at[orig,"bvc"]-r.at[(tag,f),"rv"]
                dv = d.v-line
                for cut in (.65,.85,.95):
                    keep = d.tr>=cut
                    peak = d.residual[keep&(abs(dv)<=5.)]
                    core = d.residual[keep&(abs(d.v)<=6.)]
                    safe = d.residual[keep&(abs(d.v)<=6.)&(abs(dv)>16.)]
                    rows.append(dict(file=orig,civil=d.civil.iloc[0],order=m,target=t,
                                     tag=tag,component=d.component.iloc[0],cut=cut,v_oh=line,
                                     peak_n=len(peak),peak=peak.mean(),core_n=len(core),
                                     core=core.mean(),safe_n=len(safe),safe=safe.mean()))
    a,b = pd.DataFrame(fits),pd.DataFrame(rows)
    a.to_csv("airglow_slit.csv",index=False,float_format="%.10g")
    b.to_csv("airglow_tests.csv",index=False,float_format="%.10g")
    print(a.groupby("order")[["offset","sigma","height","noise"]].median())
    print(b.query("cut==.85").groupby(["order","tag"])[["v_oh","peak","core","safe"]].median())


if __name__=="__main__":
    main()
