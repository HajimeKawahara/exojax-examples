"""Recheck the L-sequence peaks with a separately fitted column per source."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares

from analog_velocity import C, STEP, kernel, spectra
from blends import opacity
from check_atlas import read_order
from exojax.utils.information import orthramp_gaussian
from hydrides import iron
from opacity import background, water_lines
from profiles import fwhm
from sulfur import depth
from t6_trace import Column
from trace_opacity import absorption, read

E = Path("mceg/evidence")
SLOPE = {1300:.1,1550:.09,1800:.0819}
TERMS = {100:(289313,258019,.324445),102:(282830,263933,-.168055),
         103:(351571,320256,-.24),118:(153353,181111,.1761)}


def data(m,reference):
    stars = pd.read_csv(E/"analog_register.csv",index_col="name").sort_values("spin")
    widths = pd.read_csv(E/(reference+"_fits.csv")).query(
        "order==@m and method=='continuum'").set_index("name")
    order = pd.read_csv(E/"analog_register.csv").sort_values(["spin","name"]).name.to_list()
    for r,all_orders in spectra():
        w,y,var,_,_,_,_,_,z = all_orders[m]
        with np.errstate(invalid="ignore",divide="ignore"):
            good = (var>0)&(y>4*np.sqrt(var))&(z/y>.85)&(z/y<1.15)
        x = C*np.log(w)+r.BVC-stars.at[r.NAME,"rv"]
        yield r.NAME,x,y,good,stars.at[r.NAME,"spin"],C/widths.at[r.NAME,"R"],order.index(r.NAME)%2
    for c in "AB":
        w,y,e,_,ok,spin,rv = read_order(c,m)
        yield c,C*np.log(w/(1+rv/C)),y,ok&(e<.25),spin,fwhm(w.mean()),-1


def model(m,temp):
    bg = dict(np.load(f"data/op_A{m}.npz")) if temp==1300 else background(m,"A",temp,SLOPE[temp])
    o = Column(bg)
    o.p = np.zeros(7)
    # CoYuTe partition functions end at 2000 K. Keep its deepest layer
    # cross sections at that temperature in the warmer columns.
    saved = bg["temp"]
    bg["temp"] = np.minimum(saved,2000.)
    nh = 1.e-6*absorption(o,"NH3",read("NH3",o.grid))
    bg["temp"] = saved
    gases = dict(h2o=5.e-4*bg["h2o"],ch4=5.e-6*opacity(o,"CH4"),
                 h2s=20.*depth(o,None),nh3=nh)
    if m>=99:
        gases["feh"] = .001*iron(o)
    if m<=78:
        gases["co"] = 4.e-4*(bg["co"]+opacity(o,"13C-16O")/74.)
        fixed = bg["cia"]
    else:
        fixed = bg["cia"]+4.e-4*bg["co"]
    lines = water_lines(o.grid,bg["cutoff"],bg["wings"])
    hot = o.absorption(lines[lines.el>=7000.])
    edits = {k:(k,-v) for k,v in gases.items() if k!="h2o"}
    edits.update(hot_half=("h2o",-.5*hot),hot_strong=("h2o",.5*hot))
    if Path(f"data/CH4_{int(o.grid[0]//100)}.npz").exists():
        other = 5.e-6*absorption(o,"CH4",read("CH4",o.grid))
        edits["MM"] = "ch4",other-gases["ch4"]
    if m in TERMS:
        u,l,du = TERMS[m]
        o.response = lambda dt:dt
        o.lines = lines
        dl = pd.read_csv(E/"network.csv",index_col="level").at[l,"delta"]
        for key,k in [("shift",du),("reverse",-du),("unchanged",0.)]:
            edits[key] = "h2o",o.level_response({u:k,l:dl})
        one = lines[(lines.u==u)&(lines.l==l)]
        assert len(one)==1
        edits["omit"] = "h2o",edits["unchanged"][1]-o.absorption(one.assign(nu=one.nu-dl,el=one.el+dl))
    return o,fixed,gases,edits


def test(bank,m,temp,sites,guard,name,x,y,good,spin,width,fold):
    o,fixed,gases,edits = bank
    grid = C*np.log(1.e4/o.grid[::-1])
    use = good&(y>0)&np.isfinite(y)&(x>grid[0]+105.)&(x<grid[-1]-105.)
    x,y = x[use],np.log(y[use])
    train = (abs(x[:,None]-C*np.log(guard))>100.).all(axis=1)
    if train.sum()<200:
        return
    y -= np.median(y)
    k = gaussian_filter1d(kernel(float(spin)),width/STEP/2.35482)
    poly = np.polynomial.legendre.legvander(2*(x-x.mean())/np.ptp(x),4)
    inv = np.linalg.pinv(poly[train])
    gas = np.stack(list(gases.values()))
    def column(p):
        return fixed+np.einsum("i,ijk->jk",np.exp(p[:-3]),gas)+o.bg["cloud"]/(10*np.exp(p[-3]))**2
    def flux(p,tau):
        assert tau.min()>-1.e-7
        a = np.log(np.convolve(o.emit(np.maximum(0.,tau))[::-1],k,"same"))
        return np.interp(x-p[-2],grid,a)*np.exp(p[-1])
    def residual(p):
        d = y-flux(p,column(p))
        return d-poly@(inv@d[train])
    priors = dict(h2o=(.65,-2,2),ch4=(1.5,-6,4),h2s=(.55,-4,1),nh3=(1.4,-6,4),
                  feh=(2.,-5,6),co=(.5,-2,1))
    scale,lo,hi = np.array([priors[k] for k in gases]+[(.8,-2,1.4),(1.5,-7,7),(.4,-1,1)]).T
    start = np.zeros(len(scale))
    if fold>=0 and "feh" in gases:
        start[list(gases).index("feh")] = np.log(10.)
    def cost(p):
        return np.r_[residual(p)[train]/.025,(p-start)/scale]
    sol = least_squares(cost,start,bounds=(lo,hi),loss="soft_l1",ftol=2.e-6,max_nfev=160)
    if not sol.success:
        print("Fit failed",name,temp,flush=True)
        return
    p = sol.x
    r = residual(p)
    tau = column(p)
    ref = flux(p,tau)
    scatter = max(.008,1.4826*np.median(abs(r[train])))
    coeff = dict(zip(gases,np.exp(p[:-3])))
    response = {key:flux(p,tau+a*coeff[g])-ref for key,(g,a) in edits.items()}
    meta = dict(name=name,order=m,temp=temp,controls=train.sum(),noise=scatter,rv=p[-2],
                pc=10*np.exp(p[-3]),contrast=np.exp(p[-1]),bounds=abs(sol.active_mask).sum(),
                **{"scale_"+k:w for k,w in coeff.items()})
    for row in sites.itertuples():
        v = x-C*np.log(row.target)
        center = row.v if fold<0 else (row.v1 if fold==0 else row.v0)
        if not np.isfinite(center):
            center = 0.
        win = abs(v)<60.
        if win.sum()<20:
            continue
        def pad(a):
            return np.pad(np.asarray(a)[win],[(0,96-win.sum()),(0,0)][:np.ndim(a)])/scatter
        line = gaussian_filter1d(k,2./STEP)/STEP
        grid_v = (np.arange(len(k))-len(k)//2)*STEP
        peaks = {key:np.interp(v-d,grid_v,line) for key,d in [("peak",center),("rest",0.)]}
        templates = response|peaks
        nuisance = np.column_stack([.4*np.gradient(ref,v),.15*(ref-ref.mean())])
        a = orthramp_gaussian(pad(r),pad(np.column_stack([np.ones_like(v),v/60.])),
                              pad(np.column_stack(list(templates.values()))),np.ones(96),
                              gaussian_modes=pad(nuisance))
        for i,(key,g) in enumerate(templates.items()):
            q,h = float(a["q"][i]),float(a["score"][i])
            core = abs(v)<=7.
            support = (np.sum(g[win]**2)*np.median(np.diff(v))/np.sum(line**2)/STEP
                       if key in peaks else np.nan)
            yield dict(**meta,target=row.target,offset=center,proposal=key,q=q,gain=2*h-q,
                       area=h/q if q>1.e-9 else np.nan,pixels=win.sum(),support=support,
                       residual=r[core].mean() if core.any() else np.nan,
                       change=g[core].mean() if core.any() else np.nan)
    print(m,temp,name,scatter,flush=True)


if __name__=="__main__":
    tag,order,reference,*temps = sys.argv[1:]
    m = int(order)
    peaks = pd.read_csv(E/"shared_peaks.csv").query("order==@m and p_search==p_search")
    targets = pd.read_csv(E/"open.csv").query("order==@m")[["target"]]
    extra = {82:[2.18466],100:[1.78081,1.78675],103:[1.742305],118:[1.51877,1.52085]}
    if m in extra:
        targets = pd.concat([targets,pd.DataFrame(dict(target=extra[m]))])
    sites = targets.merge(peaks,how="left",on="target",validate="1:1")
    guard = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    sample = list(data(m,reference))
    results = []
    for temp in map(int,temps):
        bank = model(m,temp)
        for args in sample:
            results.extend(test(bank,m,temp,sites,guard,*args))
    assert results
    pd.DataFrame(results).to_csv(tag+".csv",index=False,float_format="%.10g")
