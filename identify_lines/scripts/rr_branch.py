"""Join orders before fitting the ammonia band in the RRISA science spectra."""

import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ammonia_transfer import UPPER,delta,family
from crowding import local_modes
from model import Order
from rr_science import C,E,SITE,atmosphere,fit,resolution,rotate,spectra,test
from trace_fit import PPM,install,trace

ORDERS = [81,82]


def joint(orders,gases):
    # Share the chemical abundances and cloud. Retain the atlas continua
    # and small velocity adjustments separately in the two training orders.
    def vector(p,i):
        return np.r_[p[:3],p[5+4*i:9+4*i],p[3:5]]
    def objective(p):
        loss = []
        for i,(o,(n,h)) in enumerate(zip(orders,gases)):
            x = vector(p,i)
            a,b = PPM*np.exp(x[7:])
            f = o.observe(o.emit(o.optical_depth(x)+a*n+b*h),x[:7])
            loss.extend([((o.y-f)/o.sigma)[o.keep],x[3:4],x[5:7]/.3])
        return np.concatenate(loss+[p[:3]/.8,p[3:5]/1.5])
    p = np.r_[np.zeros(5),orders[0].p[3:],orders[1].p[3:]]
    bounds = np.r_[1.8,1.8,1.8,6.,6.,np.tile([3.,60.,1.,1.],2)]
    upper = bounds.copy()
    upper[3:5] = np.log([150.,400.]/PPM)
    result = least_squares(objective,p,bounds=(-bounds,upper),loss="soft_l1",ftol=1.e-7)
    assert result.success
    return vector(result.x,0),vector(result.x,1)


def source(c,gas):
    orders = [Order(c,m,[2.342557515]) for m in ORDERS]
    gases = [[trace(o,name)["full"] for name in ["NH3",gas]] for o in orders]
    xs = joint(orders,gases)
    b = family()
    b = b[b.family]
    keep = b.u.isin(UPPER)
    pieces,checks = [],[]
    for o,x,g in zip(orders,xs,gases):
        a,h = install(o,x,g)
        nh3,ch4 = PPM*np.exp(x[7:])
        checks.append(dict(**o.diagnostics(),nh3=nh3,ch4=ch4))
        u = rotate(o)
        # Recover a common velocity and flux convention before joining.
        o.p[3:] = [0.,xs[0][4],0.,0.]
        now = o.observe(o.flux,o.p)
        old = delta(o,b,nh3)
        six = delta(o,b[keep],nh3)
        f = now+o.response(old)
        m = dict(six=now+o.response(old-six)-f,other=now+o.response(six)-f,all=now-f,
                 remove=now+o.response(-a)-f,nh3=o.response(.5*a),methane=o.response(.5*h))
        water,_ = local_modes(o,(SITE,))
        m.update({"water"+str(i):v for i,v in enumerate(water.T)})
        pieces.append(dict(grid=u,flux=f,**m))
    red,blue = pieces
    join = C*np.log(SITE)-107.
    v = np.arange(join-16,join+16,.5)
    def around(z):
        return np.interp(v,z["grid"],z["flux"])
    diff = np.max(abs(around(red)-around(blue)))
    print(c,gas,nh3,ch4,diff,flush=True)
    for r in checks:
        r["seam"] = diff
    left,right = blue["grid"]<join,red["grid"]>=join
    merged = {k:np.r_[blue[k][left],red[k][right]] for k in red}
    assert np.all(np.diff(merged["grid"])>0.)
    return merged,checks


def build(prefix,gas):
    rows = []
    for c in "AB":
        model,fitrows = source(c,gas)
        np.savez_compressed(prefix+"_"+c+".npz",**model)
        rows.extend(fitrows)
    pd.DataFrame(rows).to_csv(prefix+"_joint.csv",index=False,float_format="%.10g")


def project(d,key,cut):
    # Estimate the amplitude on the rest of the branch, or compare the
    # no-ammonia prediction with both position hypotheses on controls.
    use = d["train"]&(d["tr"]>=cut)
    w = d["white"](use)
    y = w(d["resid"])
    q = d["response"]
    v = d["x"]
    k = (v-v.mean())/np.ptp(v)
    ctrl = np.column_stack([d["pred"],d["pred"]*k,d["pred"]*k**2,d["shift"],d["control"][:,:6],
                            q["methane"]])
    data = np.column_stack([y,w(q["other"]),w(q["remove"])])
    j = w(ctrl)
    a,b,z = (data-j@np.linalg.lstsq(j,data,rcond=1.e-6)[0]).T
    # Remove a free NH3 strength adjustment from the position test only.
    current = b@(2*a-b)
    omitted = z@(2*a-z)
    u = w(q["nh3"])
    u -= j@np.linalg.lstsq(j,u,rcond=1.e-6)[0]
    b -= u*(u@b)/(u@u)
    return dict(**key,cut=cut,controls=len(a),current=current,omitted=omitted,norm=np.linalg.norm(b),
                amp=(b@a)/(b@b),projected=b@(2*a-b))


def run(prefix,tag,library,Rs,blaze="polynomial"):
    if 0 in Rs:
        profile = pd.read_csv(E/"instNH.csv")
    log,data = spectra(tag)
    ids = pd.read_csv(E/(tag+"_templates.csv")).query("method=='coadd'").set_index("file")
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    fits,tests,profiles,branch = [],[],[],[]
    if blaze!="polynomial":
        from rr_flat import correct
        flats = pd.read_csv(E/"rr_lamp.csv").set_index(["civil","order"]).sort_index()
    for m in ORDERS:
        sky = atmosphere(C*np.log(data[m][:,0,0].min()),C*np.log(data[m][:,0,-1].max()))
        for c in "AB":
            z = dict(np.load(f"data/{library}_{c}.npz"))
            model = z.pop("grid"),z.pop("flux"),z
            for r,spec in zip(log.itertuples(),data[m]):
                a = ids.loc[r.file]
                if (a.ratio>1)!=(c=="A"):
                    continue
                if blaze!="polynomial":
                    spec = correct(spec,blaze,m,r.civil,flats)
                for R in Rs:
                    key = dict(file=r.file,component=c,civil=r.civil,order=m,R=R)
                    power = R if R else resolution(profile,r,m)
                    d = fit(spec,r.bvc,a["rv"+c],sky,model,centers,power)
                    fits.append(dict(**key,**d["info"]))
                    prof,rows = test(d,key,SITE)
                    for cut in [.65,.85,.95]:
                        train = project(d,key,cut)
                        branch.append(train)
                        scale = np.clip(train["amp"],0.,2.)
                        for row in rows:
                            if row["cut"]==cut and "score" in row:
                                row["transfer"] = 2*scale*row["score"]-scale**2*row["q"]
                    profiles.append(prof)
                    tests.extend(rows)
            print(m,c,len(fits),flush=True)
    for name,d in [("fits",pd.DataFrame(fits)),("branch",pd.DataFrame(branch)),
                   ("scores",pd.DataFrame(tests)),("profiles",pd.concat(profiles))]:
        d.to_csv(prefix+"_"+name+".csv",index=False,float_format="%.10g")


if __name__=="__main__":
    name,mode,*args = sys.argv[1:]
    if mode=="build":
        build(name,args[0])
    elif args[-1] in ("lamp","continuum"):
        run(name,mode,args[0],list(map(int,args[1:-1])),args[-1])
    else:
        run(name,mode,args[0],list(map(int,args[1:])))
