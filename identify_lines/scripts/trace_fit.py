"""Test held-out NH3 and CH4 opacity changes in an independent emission model."""

import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from exojax.utils.information import orthramp_gaussian
from crowding import local_modes
from joint import marginalize, sky_modes
from model import Order
from profiles import C, velocity
from telluric import VMR, column_templates, parameters

PPM = np.array([2.,20.])


def trace(model,name):
    with np.load(f"data/trace{name}_{model.m}_{model.component}.npz") as data:
        for key in ("grid","pressure","temp"):
            np.testing.assert_array_equal(data[key],model.bg[key])
        return {k:1.e-6*data[k] for k in data.files if k in ["full","precise","other"]}


def fit(o,gases,keep,ppm=PPM,ceiling=(150.,400.)):
    # Abundances are uniform with height. Weak log priors and generous
    # ceilings allow departures from gas equilibrium on the adopted T-P grid.
    start = np.r_[o.p,np.zeros(len(gases))]
    bound = np.r_[1.8,1.8,1.8,3.,60.,1.,1.,np.full(len(gases),6.)]
    upper = np.r_[bound[:7],np.log(ceiling/ppm)]
    def loss(x):
        tau = o.optical_depth(x)+sum(a*g for a,g in zip(np.exp(x[7:])*ppm,gases))
        y = o.observe(o.emit(tau),x[:7])
        return np.r_[((o.y-y)/o.sigma)[keep],x[:3]/.8,x[3],x[5:7]/.3,x[7:]/1.5]
    result = least_squares(loss,start,bounds=(-bound,upper),loss="soft_l1",ftol=1.e-7)
    if not result.success:
        raise ValueError(result.message)
    return result.x


def install(o,x,gases,ppm=PPM):
    o.p = x[:7]
    partial = [g*a for g,a in zip(gases,ppm*np.exp(x[7:]))]
    o.tau = o.optical_depth(x)+sum(partial)
    o.flux = o.emit(o.tau)
    o.direct = o.observe(o.flux,o.p)
    return partial


def site(o,t,templates,sky,bvc):
    v = velocity(o.wave,t,o.rv)
    core = o.mask(t)
    trans,nuisance = sky_modes(o,t,*sky,bvc)
    key = dict(component=o.component,order=o.m,target=t)
    profile = pd.DataFrame(dict(**key,v=v[core],y=o.y[core],ref=o.ref[core],fit=o.direct[core],
        trans=trans[core],sigma=o.sigma[core],**{k:x[core] for k,x in templates.items()}))
    local,_ = local_modes(o,(t,))
    design = np.column_stack([o.ref,o.ref*v/50.,np.gradient(o.ref,v)])
    z = np.column_stack(list(templates.values()))
    rows = []
    for label,mask in [("joint",core),("clear",core&(trans>=.85))]:
        if mask.sum()<8:
            continue
        center = mask&(abs(v)<=6)
        transform = marginalize(o,mask,nuisance)
        g = transform(z)
        whiten = o.whiten(mask)
        for source,base in [("atlas",o.ref),("transfer",o.direct)]:
            r = o.y-base
            fixed = g.T@(2.*transform(r))-(g*g).sum(axis=0)
            # Marginalize small errors in strong overlapping water lines.
            result = orthramp_gaussian(whiten(r),whiten(design),whiten(z),np.ones(mask.sum()),
                             gaussian_modes=whiten(np.column_stack([nuisance,local])))
            q = np.asarray(result["q"])
            row = dict(**key,mode=label,reference=source,proposal=list(templates),
                pixels=mask.sum(),central=center.sum(),fixed=fixed,projected=2*np.asarray(result["score"])-q,
                response_norm=np.sqrt(q),fixed_norm=np.linalg.norm(g,axis=0),
                peak=z[mask].max(axis=0),minimum=z[mask].min(axis=0))
            if center.any():
                row.update(residual=np.mean(r[center]),change=z[center].mean(axis=0))
            rows.append(pd.DataFrame(row))
    return profile,rows


def run(tag,m,methane):
    d = pd.read_csv("mceg/evidence/open.csv")
    targets = list(d[d.order==m].target)
    if m==82:
        targets.append(2.18466)
    if m==77:
        targets.append(2.29393)
    bvc = np.load("data/native.npz")["bvc"]
    params = [parameters(n,np.load("data/hitran/standard_atmosphere.npz")) for n in VMR]
    sky = {t:column_templates(t,params) for t in targets}
    results,samples,rows = [],[],[]
    for c in "AB":
        o = Order(c,m,[2.342557515])
        nh3,ch4 = trace(o,"NH3"),trace(o,methane)
        gases = nh3["full"],ch4["full"]
        old = o.direct
        x = fit(o,gases,o.keep)
        a,b = install(o,x,gases)
        p,q = PPM*np.exp(x[7:])
        report = dict(**o.diagnostics(),nh3_ppm=p,ch4_ppm=q,previous_rms=np.std((o.y-old)[o.keep]))
        report.update({f"x{i}":u for i,u in enumerate(x)})
        results.append(report)
        print(c,m,p,q,report["rms_direct"],report["previous_rms"],flush=True)
        trial = dict(no_NH3=o.response(-a),no_CH4=o.response(-b),
                     no_uncertain_NH3=o.response(-p*nh3["other"]),
                     no_precise_NH3=o.response(-p*nh3["precise"]),
                     twice_NH3=o.response(a),twice_CH4=o.response(b))
        if "other" in ch4:
            trial["no_uncertain_CH4"] = o.response(-q*ch4["other"])
            trial["no_precise_CH4"] = o.response(-q*ch4["precise"])
        for t in targets:
            sample,scores = site(o,t,trial,sky[t],bvc)
            samples.append(sample)
            rows.extend(scores)
    for label,frame in [("fits",pd.DataFrame(results)),("samples",pd.concat(samples)),
                        ("tests",pd.concat(rows))]:
        frame.to_csv(tag+"_"+label+".csv",index=False,float_format="%.12g")


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
