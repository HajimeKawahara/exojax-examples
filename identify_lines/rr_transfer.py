"""Transfer frozen 2018 predictions to independent RRISA exposures."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import minimum_filter1d
from scipy.optimize import least_squares

from model import whitening
from profiles import C,control,read_order
from rr_register import smooth,spectra

E = Path("mceg/evidence")
OVERLAP = [(77,2.29393),(82,2.18466),(100,1.78081),(118,1.51877)]


def hypotheses():
    d = pd.read_csv(E/"predictions.csv")
    d = pd.concat([d,pd.DataFrame([dict(order=113,target=1.59,prediction="ppm25",
                                        source_file="sAnchor_scores.csv")])])
    bank = {}
    for name,g in d.groupby("source_file"):
        data = pd.read_csv(E/(name.split("_")[0]+"_samples.csv"))
        for r in g.itertuples():
            q = data[(data.order==r.order)&(data.target==r.target)]
            for c in "AB":
                z = q[q.component==c].sort_values("v")
                assert len(z)>0 and np.isfinite(z[r.prediction]).all()
                bank[r.order,r.target,c] = (r.prediction,z.v.values,z[r.prediction].values)
    a = pd.read_csv(E/"familyNH3_profiles.csv")
    for (m,c),z in a[a.order.isin([81,82])].groupby(["order","component"]):
        bank[m,2.18466,c] = ("six",z.v.values,z.site.values)
    sites = set((m,t) for m,t,c in bank)|set(OVERLAP)
    sites |= set(zip(*pd.read_csv(E/"open.csv")[["order","target"]].values.T))
    return bank,sorted((int(m),t) for m,t in sites)


def reference(c,m,centers):
    w,f,e,model,ok,_,rv = read_order(c,m)
    x = C*np.log(w/(1.+rv/C))
    train = ok&(w>w[0]+.001)&(w<w[-1]-.001)
    for t in centers:
        train &= abs(x-C*np.log(t))>100
    ref,_ = control(w,f,np.hypot(e,.016 if c=="A" else .014),model,train)
    return x,np.where(ok,f,np.nan),ref,rv


def calibrate(spec,r,m,stars,centers,component,R):
    x,y,tr = smooth(spec,R)
    u = x+r.bvc
    ok = np.isfinite(y)&(tr>.55)&(tr<1.25)
    train = ok.copy()
    for v,f,_,rv in stars:
        z = np.interp(u-rv,v,f,left=np.nan,right=np.nan)
        train &= minimum_filter1d(np.isfinite(z).astype(int),13,mode="constant")>0
        train &= (u-rv>v.min()+140)&(u-rv<v.max()-140)
    for t in centers:
        train &= abs(u-C*np.log(t)-18.)>110.
    if m in [82,92]:
        train &= abs(x-C*np.log(2.166117845 if m==82 else 1.94509))>300.
    if train.sum()<90:
        return
    b = (x-x.mean())/np.ptp(x)
    tt = np.log(np.clip(np.nan_to_num(tr),.15,1.25))
    dx = np.gradient(tt,x)
    pure = component in ("A","B")
    star = float(component=="A")
    def evaluate(p):
        norm,slope,curve,shift,contrast,depth,offset = p[:7]
        mix,diff = (star,0.) if pure else p[7:]
        va = u-stars[0][3]-shift+diff*.5
        vb = u-stars[1][3]-shift-diff*.5
        def blend(k):
            return sum(a*np.interp(q,s[0],s[k],left=np.nan,right=np.nan)
                      for a,q,s in zip([mix,1-mix],[va,vb],stars) if a>0)
        scale = np.exp(norm+b*slope+curve*b*b+depth*tt+offset*dx)
        return 1+(y/scale-1)/contrast,blend(1),blend(2),va,vb,mix
    def loss(p):
        f,g,*_ = evaluate(p)
        return np.r_[p[4]*(f-g)[train]/.015,p[1:4]/[.25,.25,3.],(p[4]-1)/.2,
                     p[5:7]/[.25,.85],p[8:]/1.5]
    p = [0.,0.,0.,0.,1.,0.,0.]
    lo,hi = [-2.,-1.,-1.,-7.,.45,-.75,-2.],[2.,1.,1.,7.,1.6,.75,2.]
    if not pure:
        p += [.5,0.]
        lo += [0.,-3.]
        hi += [1.,3.]
    fit = least_squares(loss,p,bounds=(lo,hi),loss="soft_l1")
    assert fit.success,fit.message
    f,g,ref,va,vb,mix = evaluate(fit.x)
    delta = f-g
    rms = np.std(delta[train])
    mad = np.median(abs(delta[train]))
    whiten,_ = whitening(delta,np.full_like(delta,max(.012,mad*1.4826)),train)
    record = dict(file=r.file,civil=r.civil,object=r.object,standard=r.standard,
                  component=component,order=m,R=R)
    stats = dict(**record,controls=train.sum(),rms=rms,mad=mad,mix=mix,
                 shift=fit.x[3],contrast=fit.x[4],depth=fit.x[5],sky=fit.x[6],
                 split=fit.x[8] if not pure else 0.,bounds=np.sum(abs(fit.active_mask)))
    return stats,record,va,vb,f,g,ref,tr,whiten


def evaluate(fit,t,bank):
    params,key,va,vb,y,ig,ref,tr,whiten = fit
    m,mix = key["order"],params["mix"]
    a,b = va-C*np.log(t),vb-C*np.log(t)
    v = mix*a+(1-mix)*b
    core = (abs(v)<=50)&np.isfinite(y+ref+tr+np.gradient(ref))
    proposals = {"coadd":ig-ref}
    if (m,t,"A") in bank:
        g = np.zeros_like(y)
        for c,x,w in zip("AB",[a,b],[mix,1-mix]):
            if w==0:
                continue
            label,u,z = bank[m,t,c]
            j = np.searchsorted(u,x).clip(1,len(u)-1)
            g += w*np.where(u[j]-u[j-1]<5.,np.interp(x,u,z,left=np.nan,right=np.nan),np.nan)
        proposals[label] = g
    rows = []
    key = dict(**key,target=t)
    for name,g in proposals.items():
        for cut in (.65,.85):
            valid = core&(tr>=cut)&np.isfinite(g)
            center = valid&(abs(v)<=6)
            k = dict(**key,proposal=name,cut=cut,n=valid.sum(),central=center.sum())
            if center.any():
                k.update(observed=(y-ref)[center].mean(),prediction=g[center].mean())
            if valid.sum()>=12 and np.ptp(v[valid])>=35:
                design = np.column_stack([ref,ref*v/50,np.gradient(ref,v)])
                r = np.column_stack([y-ref,g])
                q = whiten(valid)
                z,u = q(r).T
                k["fixed"] = (2*z-u)@u
                j = q(design)
                z,u = (q(r)-j@np.linalg.lstsq(j,q(r),rcond=None)[0]).T
                if u@u>1.e-9:
                    k.update(projected=(2*z-u)@u,amplitude=(z@u)/(u@u),norm=np.linalg.norm(u),
                             corr=(z@u)/np.sqrt((z@z)*(u@u)))
            rows.append(k)
    samples = pd.DataFrame(dict(**key,v=v[core],y=y[core],ig=ig[core],ref=ref[core],tr=tr[core],
                                delta=g[core] if len(proposals)>1 else np.nan))
    return rows,samples


if __name__=="__main__":
    tag,out,R = sys.argv[1:]
    log,data = spectra(tag)
    bank,sites = hypotheses()
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,[t for m,t in sites]])
    names = {}
    if tag=="rrMarch" or tag.startswith("rrOuter"):
        d = pd.read_csv(E/(tag+"_templates.csv"))
        assert ((d.A_better==0)|(d.A_better==d.orders)).all()
        for file,z in d.groupby("file"):
            assert z.A_better.nunique()==1
            names[file] = "A" if z.A_better.iloc[0] else "B"
    fits,tests,profiles = [],[],[]
    for m in sorted({m for m,t in sites}):
        stars = [reference(c,m,centers) for c in "AB"]
        for r,s in zip(log.itertuples(),data[m]):
            fit = calibrate(s,r,m,stars,centers,names.get(r.file,"AB"),float(R))
            if fit is None:
                continue
            fits.append(fit[0])
            for k,t in sites:
                if k==m:
                    rows,sample = evaluate(fit,t,bank)
                    tests.extend(rows)
                    profiles.append(sample)
        print(m,len(fits),flush=True)
    for label,d in zip(["fits","scores","profiles"],[pd.DataFrame(fits),pd.DataFrame(tests),pd.concat(profiles)]):
        d.to_csv(out+"_"+label+".csv",index=False,float_format="%.10g")
