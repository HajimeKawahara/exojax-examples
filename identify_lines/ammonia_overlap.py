"""Choose an IGRINS calibration away from 2.18466 µm and compare both orders."""

import sys

import numpy as np
import pandas as pd

from exojax.utils.information import orthramp_gaussian
from model import whitening
from rr_flat import correct,standard
from rr_heads import combine
from rr_science import C,E,SITE,atmosphere,fit,resolution,spectra

V = np.arange(-345.,145.,2.5)
TESTS = ["lab","lab_pair","lab_others","position","strength","branches"]
METHODS = {"continuum":None,"standard":0,"smoothed":6}


def interpolate(d):
    # Never interpolate through a missing pixel or one below the adopted cut.
    v = d["x"]-C*np.log(SITE)
    j = np.searchsorted(v,V).clip(1,len(v)-1)
    valid = d["good"][j]&d["good"][j-1]&(V>=v[0])&(V<=v[-1])&(v[j]-v[j-1]<3.)
    tr = np.minimum(d["tr"][j],d["tr"][j-1])
    valid &= (d["pred"][j]>.15)&(d["pred"][j-1]>.15)
    def sample(y):
        return np.interp(V,v,y/d["pred"].clip(.15))
    values = np.column_stack([sample(a) for a in [d["resid"],d["shift"],*d["control"].T,
                              *[d["response"][k] for k in TESTS]]])
    return np.where(valid,tr,0.),values


def compare(bank,meta):
    transmission = np.minimum.reduce([a for a,b in bank.values()])
    for cut in (.65,.85):
        use = (transmission>=cut)&(abs(V)<=50.)
        control = (transmission>=cut)&(abs(V)>=115.)
        # Selection and validation use alternating stretches outside the site.
        train = control&(V//50%2==0)
        other = control&~train
        if min(train.sum(),other.sum())<6 or use.sum()<15:
            continue
        core = np.sum(use&(abs(V)<=6.))
        blue = np.sum(use&(abs(V+22.)<=6.))
        for label in METHODS:
            a,b = [bank[label,m][1] for m in (81,82)]
            diff = a[:,0]-b[:,0]
            def spread(mask):
                return np.median(abs(diff[mask]-np.median(diff[mask])))
            row = dict(**meta,method=label,cut=cut,core=core,blue=blue,pixels=use.sum(),
                       controls=train.sum(),validation=other.sum(),train=spread(train),other=spread(other))
            for m,x in zip((81,82),(a,b)):
                r = x[:,0]
                noise = max(.01,1.4826*np.median(abs(r[control]-np.median(r[control]))))
                white = whitening(r,np.full_like(V,noise),control,lag=6)[0](use)
                def pad(z):
                    return np.pad(white(z),[(0,48-use.sum()),(0,0)][:z.ndim])
                for degree in (1,2):
                    j = np.column_stack([np.polynomial.legendre.legvander(V/50.,degree),x[:,1]])
                    z = orthramp_gaussian(pad(r),pad(j),pad(x[:,-len(TESTS):]),np.ones(48),
                                          gaussian_modes=pad(x[:,2:-len(TESTS)]))
                    for i,k in enumerate(TESTS):
                        q,h = float(z["q"][i]),float(z["score"][i])
                        yield dict(**row,order=m,noise=noise,degree=degree,proposal=k,q=q,h=h,gain=2*h-q)


def run(tag):
    if tag=="rrSlit":
        from spring_slit import slit
        log,orders = slit(tag,[81,82])
    else:
        log,orders = spectra(tag)
    if tag=="rrSpring":
        table = pd.read_csv(E/"rrShared_fits.csv").query("order in [81,82]")
    else:
        table = pd.read_csv(E/f"{tag}_templates.csv").query("method=='coadd'")
    inst = pd.read_csv(E/"instNH.csv")
    library = [dict(np.load(f"data/labModel_{c}.npz")) for c in "AB"]
    sites = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    sky = {}
    for m in (81,82):
        u = C*np.log(orders[m][:,0])
        sky[m] = atmosphere(u.min()-10.,u.max()+10.)
    for i,r in enumerate(log.itertuples()):
        bank = {}
        for m in (81,82):
            ids = table.query("order==@m").set_index("file") if tag=="rrSpring" else table.set_index("file")
            if r.file not in ids.index:
                break
            c,rv,_,star = combine(library,r,m,ids)
            R = resolution(inst,r,m)
            raw = orders[m][i]
            g = {k:a for k,a in star.items() if k in TESTS or k.startswith("blend_")}
            for label,smooth in METHODS.items():
                spec = (correct(raw,"continuum",m,r.civil,None) if smooth is None else
                        standard(raw,inst,r,m,sky[m],R,smooth))
                d = fit(spec,r.bvc,rv,sky[m],(star["grid"],star["flux"],g),sites,R,guard=115.)
                bank[label,m] = interpolate(d)
        if len(bank)==6:
            yield from compare(bank,dict(tag=tag,file=r.file,civil=r.civil,component=c))
        print(tag,i,flush=True)


if __name__=="__main__":
    name,tag = sys.argv[1:]
    d = pd.DataFrame(run(tag))
    assert len(d)>0
    d.to_csv(name+".csv",index=False,float_format="%.10g")
