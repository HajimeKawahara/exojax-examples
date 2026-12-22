"""Profile the common position correction with local width and amplitude freedom."""

import sys

import numpy as np
import pandas as pd

from ammonia_blaze import C, E, SITE, TESTS, V, orthramp_gaussian, samples, whitening

STEPS = np.arange(-4,11)
NAMES = ["far_drop"]+[f"far_{k}{i}" for i in STEPS for k in "psw"]


def profile(key,r,j,modes,w,use,core,g,scale,size):
    def pad(y):
        return np.pad(w(y),[(0,size-use.sum()),(0,0)][:y.ndim])
    y = r-g[:,NAMES.index("far_p4")]
    shift = g-g[:,[NAMES.index("far_p4")]]
    out = orthramp_gaussian(pad(y),pad(j),pad(shift),np.ones(size),gaussian_modes=pad(modes))
    z = np.asarray(out["normal_residual"])
    a = np.asarray(out["normal_responses"]).T
    omission = a[0]@(a[0]-2*z)
    old = shift[:,NAMES.index("far_p0")]
    key.update(pixels=use.sum(),core=np.mean(((y-old)/scale)[core]),
               prediction=-np.mean((old/scale)[core]))
    p,s,b = np.moveaxis(a[1:].reshape(len(STEPS),3,-1),1,0)
    # Projected line changes retain the prior rows. The fitted multipliers
    # are local linear approximations around each exact position calculation.
    mode = np.stack([s-p,b-p],axis=2)
    gram = mode.swapaxes(1,2)@mode
    h = np.einsum("inj,in->ij",mode,z-p)
    fixed = np.sum(p*(p-2*z),axis=1)
    for choice,k in [("fixed",None),("finite",1.),("free",0.)]:
        theta = np.zeros_like(h) if k is None else np.einsum(
            "ijk,ik->ij",np.linalg.pinv(gram+k*np.eye(2)),h)
        loss = fixed-np.sum(theta*h,axis=1)
        for i,step in enumerate(STEPS):
            yield dict(**key,shape=choice,step=step/4.,gain=loss[4]-loss[i],
                       drop=omission-loss[i],
                       strength=1+.2*theta[i,0],width=1+.3*theta[i,1])


def igrins(tag):
    TESTS[:] = NAMES
    for meta,bank,tr,diag in samples(tag,"nhGrid{}"):
        use = (tr>=.85)&(abs(V)<=50.)
        ctrl = (tr>=.85)&(abs(V)>=115.)
        train = ctrl&(V//50%2==0)
        core = use&(abs(V)<=6.)
        if min(train.sum(),(ctrl&~train).sum())<6 or use.sum()<15 or core.sum()<2 or (use&(abs(V+22.)<=6.)).sum()<2:
            continue
        for m in (81,82):
            cal = np.column_stack([diag[k,m][0] for k in ("cross","continuum","lamp")])
            for method in ("cross","standard"):
                x = bank[method,m][1]
                r = x[:,0]
                residual = r-x[:,NAMES.index("far_p4")-len(NAMES)]
                noise = max(.01,1.4826*np.median(abs(residual[ctrl]-np.median(residual[ctrl]))))
                w = whitening(residual,np.full_like(V,noise),ctrl,lag=6)[0](use)
                j = np.column_stack([np.ones(len(V)),V/50.,x[:,1]])
                key = dict(**meta,order=m,method=method)
                yield from profile(key,r,j,np.c_[x[:,2:-len(TESTS)],cal],w,use,core,
                                   x[:,-len(TESTS):],1.,48)


def crires():
    from eso_science import load,atmosphere,identity,registered,fit
    log = pd.read_csv(E/"eso_split.csv").query("chip==53 and frame>=2")
    lamp = pd.read_csv(E/"eso_lsf.csv").query("chip==53")
    data = np.load("data/eso_split.npz")
    ids = identity()
    x = load(data,log.key.iloc[0])[0]
    sky = atmosphere(x[0]-30.,x[-1]+30.)
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    for row in log.itertuples():
        c = ids[row.trace]
        u,f,e,_ = registered(data,row.key,lamp)
        spec = np.exp(u/C),None,None,f,e**2
        lib = dict(np.load(f"data/nhGrid{c}_{c}.npz"))
        star = lib.pop("grid"),lib.pop("flux"),lib
        d = fit(spec,row.bvc,17. if c=="A" else 20.,sky,star,centers,60000.)
        v = d["x"]-C*np.log(SITE)
        use = d["good"]&(d["tr"]>=.85)&(abs(v)<=50.)
        assert not np.any(use&d["train"])
        y = d["pred"]
        design = np.column_stack([y,v*y/50.,d["shift"]])
        g = np.column_stack([d["response"][k] for k in NAMES])
        key = dict(file=row.key,civil=row.frame,order=81,component=c,method="dual",tag="CRIRES")
        yield from profile(key,d["resid"],design,d["control"],d["white"](use),use,
                           use&(abs(v)<=6.),g,y.clip(.1),128)


if __name__=="__main__":
    name,tag = sys.argv[1:]
    d = pd.DataFrame(crires() if tag=="CRIRES" else igrins(tag))
    assert len(d) and np.isfinite(d.select_dtypes("number")).all().all()
    d.to_csv(name+".csv",index=False,float_format="%.10g")
