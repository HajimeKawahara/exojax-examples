"""Compare RRISA pointing offsets with Bedin et al. (2024) and spectral IDs."""

from pathlib import Path

import numpy as np
import pandas as pd

E = Path("mceg/evidence")


def orbit(jd):
    # Bedin et al. 2024, Table 2, data-fit. Use the B relative to A
    # orientation in their Figure 4 and only the unsigned radial separation.
    a,au,e,period,epoch = 1.764,3.52,.344,26.55,2018.060
    i,w,node = np.deg2rad([79.92,136.67,130.02])
    n = 2*np.pi/period
    mean = (2000.+(jd-2451545.)/365.25-epoch)*n
    u = mean
    for _ in range(8):
        u -= (u-e*np.sin(u)-mean)/(1-e*np.cos(u))
    x,y = np.cos(u)-e,np.sqrt(1-e**2)*np.sin(u)
    h = x*np.cos(w)-y*np.sin(w)
    k = (x*np.sin(w)+y*np.cos(w))*np.cos(i)
    east = -a*(h*np.sin(node)+k*np.cos(node))
    north = -a*(h*np.cos(node)-k*np.sin(node))
    dv = n*au*4.74047*np.sin(i)*(-np.sin(u)*np.sin(w)+np.sqrt(1-e**2)*np.cos(u)*np.cos(w))
    return east,north,abs(dv)/(1-e*np.cos(u))


def audit():
    raw = pd.read_csv("data/raw_log.csv",low_memory=False)
    raw = raw[raw.FACILITY=="Gemini South"].set_index("FILENAME")
    reduced = pd.read_csv("data/reduced_log.csv",low_memory=False).set_index("FILENAME")
    for tag in ("rrSpring","rrFeb","rrMarch"):
        for r in pd.read_csv(E/(tag+"_archive.csv")).itertuples():
            def frames(name):
                block = reduced.loc[name]
                ids = [f"SDCH_{r.civil}_{int(j):04d}.fits" for j in block.FILES.split() if j!="999"]
                return raw.loc[ids]
            science = frames(r.file.split(".")[0]+".fits")
            std = frames(f"SDCH_{r.civil}_{r.standard_id:04d}.fits")
            assert (science.PROGID==r.program).all()
            assert (std.OBJNAME==r.standard).all()
            d = science.groupby("FRAMETYPE")[["RA","DEC"]].mean()
            # In 2018 both sources were on the slit at one nod position.
            # The 999 entries are placeholders in the reduction log.
            assert set(d.index)==({"A"} if tag=="rrSpring" else {"A","B"})
            east,north,speed = orbit(science.JD.mean())
            yield dict(tag=tag,file=r.file,program=r.program,civil=r.civil,object=r.object,
                       nod="".join(science.FRAMETYPE),frames=len(science),standard=r.standard,
                       header_id=r.standard_id,listed=r.listed,
                       minutes=1440*(std.JD.mean()-science.JD.mean()),
                       delta_am=std.AM.astype(float).mean()-science.AM.astype(float).mean(),
                       ra=d.RA.mean(),dec=d.DEC.mean(),east=east,north=north,speed=speed)


def check(log):
    for tag,source in (("rrMarch","rrMarch"),("rrFeb","rrOuter")):
        matches = pd.read_csv(E/(source+"_templates.csv"))
        for (night,method),z in matches.groupby(["civil","method"]):
            entry = log[(log.tag==tag)&(log.civil==night)]
            a,b = z[z.ratio>1],z[z.ratio<1]
            assert (a.A_better==a.orders).all() and (b.A_better==0).all()
            x,y = entry.east.mean(),entry.north.mean()
            record = dict(civil=night,method=method,orders=z.orders.sum(),
                          orbit_east=x,orbit_north=y,orbit_speed=entry.speed.mean(),
                          split=b.rvB.median()-a.rvA.median())
            if tag=="rrMarch":
                aa,bb = (entry[entry.file.isin(f.file)].iloc[0] for f in (a,b))
                dx = 3600*(bb.ra-aa.ra)*np.cos(np.deg2rad(entry.dec.mean()))
                dy = 3600*(bb.dec-aa.dec)
                record.update(labelA=aa.object,labelB=bb.object,east=dx,north=dy,
                              distance=np.hypot(dx-x,dy-y),reverse=np.hypot(dx+x,dy+y))
            yield record


if __name__=="__main__":
    log = pd.DataFrame(audit())
    ref = pd.DataFrame(check(log))
    log.to_csv("rr_log.csv",index=False,float_format="%.12g")
    ref.to_csv("rr_orbit.csv",index=False,float_format="%.9g")
    print(log.groupby("tag").agg(exposures=("frames","sum"),am_bad=("delta_am",lambda a:(abs(a)>.1).sum())))
    print(ref[ref.method=="coadd"].round(3).to_string(index=False))
