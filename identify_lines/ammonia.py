"""Transfer NH3 catalogue changes to coadds and single-molecule model spectra."""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from catalog import C,partition,strengths
from hotparts import DIR,LISTS
from model import Order
from profiles import velocity
from telluric import VMR,column_templates,parameters
from trace_fit import PPM,install,site,trace
from trace_opacity import absorption,read


def replace(d,state,key):
    e = state[key]
    u,l = d.u.values-1,d.l.values-1
    return d.assign(nu=e[u]-e[l],el=e[l])


def lines(d,targets,state):
    rows = []
    pf = partition(str(DIR/LISTS["NH3"]))
    for t in targets:
        part = d[abs(d.nu-1.e4/t)<4.].copy()
        part["s"] = strengths(1300.,part.A.values,part.g.values,part.nu.values,part.el.values,pf)
        for name in ["current","old","initial"]:
            nu = replace(part,state,name).nu
            part[name] = nu
            part[name+"_v"] = C*np.log(1.e4/t/nu)
        near = np.min(np.abs(part[["current_v","old_v","initial_v"]]),axis=1)<65.
        part["changed"] = np.maximum(abs(part.old-part.nu),abs(part.initial-part.nu))*part.s
        rows.append(pd.concat([part[near].nlargest(30,k) for k in ["s","changed"]])
                    .drop_duplicates(["u","l"]).assign(target=t))
    return pd.concat(rows,ignore_index=True)


def compare_fig(o,variants,column=4):
    # Calibrate against the single-molecule spectrum with no observed flux.
    # A free contrast, RV and small first-order change in blur absorb the
    # differing atmospheric structure and rotational kernel.
    i = 6 if o.component=="A" else 7
    path = f"data/fig{i}_panel_b_single_molecule_spectra.txt"
    w,f = np.loadtxt(path,usecols=[0,column],unpack=True)
    j = np.searchsorted(w,o.wave).clip(1,len(w)-1)
    x = C*np.log(o.wave)
    v = x-x.mean()
    def high(a):
        b = np.log(a)
        return b-gaussian_filter1d(b,50./np.median(np.diff(v)))
    y = high(np.interp(o.wave,w,f))
    use = o.keep&(C*np.log(w[j]/w[j-1])<4.)
    # A common grey column regularizes the continuum of the isolated gas.
    bg = o.bg["cloud"]/np.square(4.)+o.bg["cia"]
    fits = []
    for key,tau in variants.items():
        def loss(z):
            a,dv,b,curvature = z
            flux = o.observe(o.emit(bg+np.exp(a)*tau),np.r_[o.p[:3],dv,0.,0.,0.])
            g = high(flux)
            return (y-b*g-curvature*np.gradient(np.gradient(g,v),v))[use]
        fit = least_squares(loss,[0.,0.,1.,0.],bounds=([-3.,-8.,.1,-35.],[3.,8.,4.,35.]),
                            ftol=1.e-6,max_nfev=100)
        assert fit.success,fit.message
        a,dv,b,k = fit.x
        fits.append(dict(version=key,controls=use.sum(),factor=np.exp(a),rv=dv,scale=b,curvature=k,
                         residual=np.std(fit.fun),r2=1.-np.mean(fit.fun**2)/np.mean(y[use]**2)))
    return pd.DataFrame(fits).assign(component=o.component,order=o.m)


def run(tag,m):
    table = pd.read_csv("mceg/evidence/open.csv")
    targets = list(table[table.order==m].target)
    if m==82:
        targets.append(2.18466)
    if m==77:
        targets.append(2.29393)
    bvc = np.load("data/native.npz")["bvc"]
    params = [parameters(n,np.load("data/hitran/standard_atmosphere.npz")) for n in VMR]
    sky = {t:column_templates(t,params) for t in targets}
    fit = pd.read_csv(f"mceg/evidence/trHITEMP{m}_fits.csv")
    state = dict(np.load("data/coyute.npz"))
    profiles,changes,fig = [],[],[]
    for c in "AB":
        o = Order(c,m,[2.342557515])
        x = fit.loc[fit.component==c,[f"x{i}" for i in range(9)]].values[0]
        a,b = install(o,x,[trace(o,"NH3")["full"],trace(o,"HITEMP")["full"]])
        d = read("NH3",o.grid)
        if c=="A":
            lines(d,targets,state).to_csv(tag+"_positions.csv",index=False,float_format="%.12g")
        variants = {"current":a}
        for key in ["old","initial"]:
            changed = replace(d,state,key)
            tau = absorption(o,"NH3",changed)
            variants[key] = 1.e-6*PPM[0]*np.exp(x[7])*tau
            print(c,m,key,flush=True)
        fig.append(compare_fig(o,variants))
        # Atlas is tested with both possible earlier releases. The direct
        # comparison uses the same fitted parameters for all three versions.
        delta = {key+"_to_current":-o.response(z-a) for key,z in variants.items() if key!="current"}
        for t in targets:
            profile,test = site(o,t,delta,sky[t],bvc)
            profiles.append(profile)
            changes.extend(test)
    for name,z in [("profiles",profiles),("versions",fig),("scores",changes)]:
        d = pd.concat(z,ignore_index=True)
        if name=="scores":
            # For the independent atmosphere start with the earlier model.
            # Recompute the gain against it with the appropriate norm.
            direct = d.reference=="transfer"
            d.loc[direct,"fixed"] += 2*d.loc[direct,"fixed_norm"]**2
            d.loc[direct,"projected"] += 2*d.loc[direct,"response_norm"]**2
            d.loc[direct,"residual"] += d.loc[direct,"change"]
        d.to_csv(tag+"_"+name+".csv",index=False,float_format="%.12g")


if __name__=="__main__":
    run(sys.argv[1],int(sys.argv[2]))
