"""Test the overlapping NH3 orders with lamp and other-night response curves."""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from ammonia_overlap import METHODS, TESTS, V, compare, interpolate
from exojax.utils.information import orthramp_gaussian
from model import whitening
from rr_flat import P, standard
from rr_heads import combine
from rr_science import C, E, SITE, atmosphere, fit, resolution, spectra


def divide(raw,profile):
    flux = raw.copy()
    keep = (profile>.15)&(P>75)&(P<2034)
    scale = np.where(keep,profile,np.nan)
    flux[3] /= scale
    flux[4] /= scale**2
    return flux


def reference(data,r,inst,m,sky):
    # The unit numerator gives the inverse standard response directly.
    proxy = data.copy()
    proxy[3:5] = 1.
    exact = 1./standard(proxy,inst,r,m,sky,resolution(inst,r,m),0)[3]
    k = np.isfinite(exact)
    smooth = gaussian_filter1d(np.interp(P,P[k],np.log(exact[k])),4.)
    return exact,smooth


def samples(tag,model):
    if tag=="rrSlit":
        from spring_slit import slit
        log,orders = slit(tag,[81,82])
    else:
        log,orders = spectra(tag)
    shared = tag=="rrSpring"
    table = pd.read_csv(E/"rrShared_fits.csv" if shared else E/f"{tag}_templates.csv")
    inst = pd.read_csv(E/"instNH.csv")
    lamp = pd.read_csv(E/("lamp_2018.csv" if log.civil.min()<20190000 else "rr_lamp.csv"))
    sites = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    lib = [dict(np.load(f"data/{model.format(c)}_{c}.npz")) for c in "AB"]
    pool = []
    for m in (81,82):
        ids = (table.query("order==@m") if shared else table.query("method=='coadd'")).set_index("file")
        u = C*np.log(orders[m][:,0])
        sky = atmosphere(u.min()-10.,u.max()+10.)
        flats = lamp[lamp.order==m].pivot(index="pixel",columns="civil",values="flat")
        standards = {}
        for row in log.drop_duplicates(["civil","standard_id"]).itertuples():
            standards[row.civil,row.standard_id,row.standard] = reference(orders[m][row.Index],row,inst,m,sky)
        pool.append((m,ids,sky,flats,standards))
    for r in log.itertuples():
        bank,diagnostics = {},{}
        for m,ids,sky,flats,standards in pool:
            if r.file not in ids.index:
                break
            raw = orders[m][r.Index]
            c,rv,_,star = combine(lib,r,m,ids)
            modes = {k:a for k,a in star.items() if k in TESTS or k.startswith("blend_")}
            R = resolution(inst,r,m)
            exact = standards[r.civil,r.standard_id,r.standard][0]
            others = [b for (day,_,hip),(_,b) in standards.items() if day!=r.civil and hip!=r.standard]
            assert others
            cross = np.exp(np.median(others,axis=0))
            flat = flats.loc[:,flats.columns!=r.civil].median(axis=1).values
            with np.errstate(invalid="ignore",divide="ignore"):
                plp = raw[3]/raw[8]
                plp /= np.nanmedian(plp)
            for label,curve in [("continuum",plp),("standard",exact),("cross",cross),("lamp",flat)]:
                spec = standard(raw,inst,r,m,sky,R,0) if label=="standard" else divide(raw,curve)
                result = fit(spec,r.bvc,rv,sky,(star["grid"],star["flux"],modes),sites,R,guard=115.)
                tr,rows = interpolate(result)
                v = result["x"]-C*np.log(SITE)
                with np.errstate(invalid="ignore",divide="ignore"):
                    cal = np.log(exact/curve)
                cal = np.interp(V,v,cal)
                tr[~np.isfinite(cal)] = 0.
                bank[label,m] = tr,rows
                diagnostics[label,m] = cal,np.interp(V,v,P),len(others)
        if len(bank)!=8:
            continue
        transmission = np.minimum.reduce([t for t,x in bank.values()])
        key = dict(file=r.file,civil=r.civil,component=c,tag=tag)
        yield key,bank,transmission,diagnostics
        print(tag,r.Index,flush=True)


def plan(tag):
    for key,bank,transmission,diagnostics in samples(tag,"labModel"):
        for line in compare(bank,key):
            if line["proposal"]!="lab_pair":
                continue
            lab,m,degree = line["method"],line["order"],line["degree"]
            use = (transmission>=line["cut"])&(abs(V)<=50.)
            base = np.polynomial.legendre.legvander(V[use]/50.,degree)
            def remove(y):
                return y-base@np.linalg.lstsq(base,y,rcond=None)[0]
            cal,pixel,n = diagnostics[lab,m]
            x,y = (bank[lab,k][1][use] for k in (m,163-m))
            error = remove(cal[use])
            signal = remove(x[:,-len(TESTS)+TESTS.index("lab_pair")])
            d = remove(x[:,0]-y[:,0])
            def amplitude(a):
                return a@signal/(signal@signal)
            yield dict(**line,pixel=np.interp(0.,V,pixel),other_standards=n,
                       cal_rms=np.std(error),cal_amp=amplitude(error),
                       order_rms=np.std(d),order_amp=amplitude(d),
                       line_rms=np.std(signal),core_residual=x[abs(V[use])<=6.,0].mean() if line["core"] else np.nan)


def sensitivity(tag,model):
    disk = model=="waterBand81"
    if disk:
        TESTS[:] = ["far","far_pair_old","far_pair_drop","far_pair_lab"]
    for key,bank,tr,diag in samples(tag,model):
        for cut in (.65,.85):
            use = (tr>=cut)&(abs(V)<=50.)
            ctrl = (tr>=cut)&(abs(V)>=115.)
            train = ctrl&(V//50%2==0)
            if min(train.sum(),(ctrl&~train).sum())<6 or use.sum()<15:
                continue
            if min((use&(abs(V-x)<=6.)).sum() for x in (0.,-22.))<2:
                continue
            for m in (81,82):
                # The standards and lamp give three independent alternatives
                # to the observed standard. Their errors can be correlated.
                cal = np.column_stack([diag[k,m][0] for k in ("cross","continuum","lamp")])
                for how in ("cross","standard"):
                    x = bank[how,m][1]
                    r = x[:,0].copy()
                    modes = x[:,2:-len(TESTS)]
                    if disk:
                        far,old,drop,lab = x[:,-4:].T
                        r -= far
                        # Improvement from the alternative to the reference.
                        tests = dict(old=old-far,drop=drop-far,lab=lab-far)
                    else:
                        tests = dict(old=x[:,-len(TESTS)+TESTS.index("lab_pair")])
                    noise = max(.01,1.4826*np.median(abs(r[ctrl]-np.median(r[ctrl]))))
                    white = whitening(r,np.full_like(V,noise),ctrl,lag=6)[0](use)
                    def pad(y):
                        return np.pad(white(y),[(0,48-use.sum()),(0,0)][:y.ndim])
                    base = np.column_stack([np.ones(len(V)),V/50.,x[:,1]])
                    for choice,j,g in [("fixed",base,modes),("finite",base,np.c_[modes,cal]),
                                       ("free",np.c_[base,cal],modes),("quadratic",np.c_[base,(V/50.)**2],modes)]:
                        z = orthramp_gaussian(pad(r),pad(j),pad(np.column_stack(list(tests.values()))),
                                              np.ones(48),gaussian_modes=pad(g))
                        for i,label in enumerate(tests):
                            q,h = float(z["q"][i]),float(z["score"][i])
                            if disk:
                                h = q-h
                            yield dict(**key,model=model,order=m,cut=cut,method=how,calibration=choice,
                                       alternative=label,n=use.sum(),noise=noise,q=q,h=h,gain=2*h-q)


if __name__=="__main__":
    name,tag,*model = sys.argv[1:]
    METHODS.clear()
    METHODS.update(dict.fromkeys(["continuum","standard","cross","lamp"]))
    d = pd.DataFrame(sensitivity(tag,*model) if model else plan(tag))
    assert len(d)
    d.to_csv(name+".csv",index=False,float_format="%.9g")
