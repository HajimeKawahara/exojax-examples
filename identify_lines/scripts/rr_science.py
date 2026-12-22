"""Fit RRISA science pixels before any division by a telluric standard."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix

from ammonia_transfer import SITE,UPPER,delta,family,setup
from crowding import local_modes
from exojax.postproc.spin_rotation import convolve_rigid_rotation
from exojax.utils.information import orthramp_gaussian
from model import Order,whitening
from rr_register import C,read_order,spectra
from telluric import V,VMR,parameters,tau

E = Path("mceg/evidence")
DX = .5


def resolution(table,r,m):
    d = table[(table.order==m)&(table.ok==True)]
    visit = d[(d.civil==r.civil)&(d.standard_id==r.standard_id)].set_index("part")
    sections = visit.fwhm.reindex(["blue","center","red"])
    if sections.isna().any():
        season = d[d.civil//10000==r.civil//10000]
        sections = sections.fillna(season.groupby("part").fwhm.median())
        sections = sections.fillna(visit.fwhm.get("all",season.fwhm.median()))
    assert np.isfinite(sections).all()
    return C/sections.values


def sampler(x,u,R):
    if np.ndim(R)==0:
        return lambda y:np.interp(x,u,gaussian_filter1d(y,C/(R*2.35482*DX)))
    # Interpolate the A0 widths along the rectified order. Each detector
    # sample sees its own Gaussian on the fine observed velocity grid.
    sigma = np.interp(np.arange(len(x)),[430,1055,1680],C/(R*2.35482))
    n = int(np.ceil(5*sigma.max()/DX))
    j = np.searchsorted(u,x)[:,None]+np.arange(-n,n+1)
    j = j.clip(0,len(u)-1)
    k = np.exp(-.5*((u[j]-x[:,None])/sigma[:,None])**2)
    k /= k.sum(axis=1,keepdims=True)
    kernel = csr_matrix((k.ravel(),j.ravel(),np.arange(len(x)+1)*j.shape[1]),shape=(len(x),len(u)))
    np.testing.assert_allclose(kernel@np.ones(len(u)),1.,atol=1.e-12)
    return kernel.dot


def atmosphere(start,stop):
    data = np.load("data/hitran/standard_atmosphere.npz")
    x = np.arange(start-40,stop+40,DX)
    z = np.zeros((4,len(x)))
    for name in VMR:
        p = parameters(name,data)
        row = {"H2O":0,"CH4":1,"CO2":2}.get(name,3)
        for i in range(0,len(x),480):
            u = x[i]+120.
            q = slice(i,i+480)
            z[row,q] += np.interp(x[q]-u,C*np.log1p(V/C),tau(np.exp(u/C),p))
    return x,z


def rotate(o):
    step = C*np.log(o.grid[1]/o.grid[0])
    v = step*np.arange(-int(60/step),int(60/step)+1)
    k = np.asarray(convolve_rigid_rotation(1.*(v==0),v,read_order(o.component,o.m)[5]))
    o.kernel = k/k.sum()
    o.nu = o.grid[::-1]
    o.x = (1.e4*(1+o.rv/C)/o.nu-o.wave.mean())/np.ptp(o.wave)
    return C*np.log(1.e4/o.nu)


def star(c,m):
    modes = {}
    if m in (81,82):
        o,a,b,ppm = setup(c,m)
        lines = family()
        branch = lines[lines.family]
        diff = delta(o,branch,ppm)
        six = delta(o,branch[branch.u.isin(UPPER)],ppm)
        grid = rotate(o)
        now = o.observe(o.flux,o.p)
        f = now+o.response(diff)
        modes["six"] = now+o.response(diff-six)-f
        modes["other"] = now+o.response(six)-f
        modes["all"] = now-f
        water,_ = local_modes(o,(SITE,))
        for i,g in enumerate(water.T):
            modes["water"+str(i)] = g
        modes["nh3"] = o.response(.5*a)
        modes["methane"] = o.response(.5*b)
    else:
        o = Order(c,m)
        grid = rotate(o)
        f = o.observe(o.flux,o.p)
    return grid,f,modes


def fit(spec,bvc,rv,sky,model,centers,R,degree=6,guard=110.):
    # A smooth throughput absorbs the blaze. Form the source times the
    # transmission on the observer grid before applying the instrumental LSF.
    w,_,_,raw,var = spec[:5]
    x = C*np.log(w)
    u,z = sky
    h,f,modes = model
    sample = sampler(x,u,R)
    scale = np.nanpercentile(raw,80)
    y = raw/scale
    err = np.sqrt(var.clip(0))/scale
    good = np.isfinite(y+err)&(err>0)&(y>0)&(y<2.)
    good &= (x+bvc-rv>h[0]+85)&(x+bvc-rv<h[-1]-85)
    train = good&(sample(np.exp(-z.sum(0)))>.15)
    for t in centers:
        train &= abs(x+bvc-rv-C*np.log(t))>guard
    assert train.sum()>85
    basis = np.polynomial.legendre.legvander(2*(x-x.mean())/np.ptp(x),degree)
    def eval_model(p):
        t = np.exp(-np.interp(u-p[4],u,np.exp(p[:4])@z))
        v = u+bvc-rv-p[5]
        source = 1+p[6]*(np.interp(v,h,f)-1.)
        throughput = np.exp(basis@p[7:])
        return v,t,source,throughput
    def objective(p):
        v,t,s,b = eval_model(p)
        error = (b*sample(s*t)-y)/np.hypot(err,.018)
        return np.r_[error[train],p[:6]/[1.6,.3,.3,.35,1.,2.],(p[6]-1.)/.3,p[8:]/.4]
    p = np.zeros(8+degree)
    p[6] = 1.
    _,t,s,_ = eval_model(p)
    eta = np.log(y[train]/sample(s*t)[train].clip(.1))
    p[7:] = np.linalg.lstsq(basis[train],eta,rcond=None)[0]
    bound = np.r_[3.5,1.,1.,1.,3.,7.,1.7,np.full(degree+1,3.)]
    lo = -bound
    lo[6] = .35
    result = least_squares(objective,p.clip(lo,bound),bounds=(lo,bound),loss="soft_l1")
    assert result.success,result.message
    p = result.x
    v,t,s,b = eval_model(p)
    pred,tr = sample(s*t),sample(t)
    resid = y/b-pred
    train &= tr>.65
    mad = np.median(abs(resid[train]))
    sigma = np.hypot(err/b,max(.01,1.4826*mad))
    white,_ = whitening(resid,sigma,train)
    ctrl = [sample(s*t*np.interp(u-p[4],u,g))*k*np.exp(a)
            for g,k,a in zip(z,[.15,.1,.1,.1],p[:4])]
    ctrl.append(.4*sample(s*np.gradient(t,DX)))
    ctrl.append(.15*sample((s-1)*t))
    response = {name:p[6]*sample(t*np.interp(v,h,g)) for name,g in modes.items()}
    ctrl.extend(g for k,g in response.items() if k.startswith(("water","blend_")) or k in ("nh3","methane"))
    info = dict(controls=train.sum(),mad=mad,water=np.exp(p[0]),ch4=np.exp(p[1]),co2=np.exp(p[2]),
                dry=np.exp(p[3]),sky=p[4],rv=rv+p[5],contrast=p[6],bounds=np.sum(result.active_mask!=0))
    if np.ndim(R)>0:
        info.update(R_blue=R[0],R_center=R[1],R_red=R[2])
    return dict(x=x+bvc-rv-p[5],good=good,tr=tr,resid=resid,pred=pred,
                shift=p[6]*sample(t*np.interp(v,h,np.gradient(f,h))),
                train=train,response=response,control=np.column_stack(ctrl),white=white,
                info=info,error=err/b,contrast=p[6],throughput=b*scale)


def test(d,key,t,proposals=None):
    v = d["x"]-C*np.log(t)
    inside = d["good"]&(abs(v)<=70)
    g = d["response"]
    r,y,tr = d["resid"],d["pred"],d["tr"]
    k = tr.clip(.05)*d["contrast"]
    names = proposals if proposals is not None else (["six","all"] if g and t==SITE else [])
    prof = pd.DataFrame(dict(**key,target=t,v=v[inside],tr=tr[inside],raw=(y+r)[inside],base=y[inside],
                    error=d["error"][inside],residual=(r/k)[inside],**{n:(g[n]/k)[inside] for n in names}))
    rows = []
    for cut in [.65,.85,.95]:
        use = inside&(abs(v)<=50)&(tr>=cut)
        core = use&(abs(v)<=6)
        row = dict(**key,target=t,cut=cut,pixels=use.sum(),central=core.sum())
        if core.any():
            row.update(obs=np.mean((r/k)[core]),transmission=tr[core].mean())
        if names and use.sum()>=12:
            w = d["white"](use)
            temp = np.column_stack([g[n] for n in names])
            size = max(64,1 << (int(use.sum())-1).bit_length())
            def pad(a):
                return np.pad(w(a),[(0,size-use.sum()),(0,0)][:a.ndim])
            design = np.column_stack([y,y*v/50.,d["shift"]])
            for scale in (0.,1.,3.):
                ctrl = d["control"].copy()
                ctrl[:,6:] *= scale
                a = orthramp_gaussian(pad(r),pad(design),pad(temp),np.ones(size),gaussian_modes=pad(ctrl))
                for i,n in enumerate(names):
                    q,h = float(a["q"][i]),float(a["score"][i])
                    item = dict(**row,proposal=n,scale=scale,q=q,score=h,amp=h/q if q>1.e-12 else np.nan,projected=2*h-q,
                                fixed=w(g[n])@(2*w(r)-w(g[n])))
                    if core.any():
                        item["change"] = np.mean((g[n]/k)[core])
                    rows.append(item)
        else:
            rows.append(row)
    return prof,rows


def run(prefix,tag,R,orders):
    log,data = spectra(tag)
    mapping = pd.read_csv(E/(tag+"_templates.csv")).query("method=='coadd'").set_index("file")
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    targets = pd.read_csv(E/"open.csv")
    fits,tests,profiles = [],[],[]
    for m in orders:
        ts = targets.loc[targets.order==m,"target"].tolist()
        if m==82:
            ts.append(SITE)
        sky = atmosphere(C*np.log(data[m][:,0,0].min()),C*np.log(data[m][:,0,-1].max()))
        for c in "AB":
            model = star(c,m)
            for record,spec in zip(log.itertuples(),data[m]):
                a = mapping.loc[record.file]
                if (a.ratio>1)!=(c=="A"):
                    continue
                key = dict(file=record.file,component=c,civil=record.civil,order=m,R=R)
                d = fit(spec,record.bvc,a["rv"+c],sky,model,centers,R)
                fits.append(dict(**key,**d["info"]))
                for t in ts:
                    prof,rows = test(d,key,t)
                    profiles.append(prof)
                    tests.extend(rows)
            print(m,c,len(fits),flush=True)
    for name,z in [("fits",pd.DataFrame(fits)),("scores",pd.DataFrame(tests)),("profiles",pd.concat(profiles))]:
        z.to_csv(prefix+"_"+name+".csv",index=False,float_format="%.10g")


if __name__=="__main__":
    prefix,tag,R,*orders = sys.argv[1:]
    run(prefix,tag,int(R),list(map(int,orders)))
