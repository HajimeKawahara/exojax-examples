"""Compare spatial calibration hypotheses away from every Table 4 feature."""

from zipfile import ZipFile

from exojax.utils.information import orthramp
import jax
import numpy as np
import pandas as pd

from edge_register import matched
from epochs import C,exposures
from nod_contrast import E,ORDERS,observations

P = np.arange(2048)
PROJECT = jax.jit(orthramp)


def evaluate(m,raw,ids,slit,nod,scale,targets):
    (b,eb,_),(a,ea,_) = slit
    standard = []
    shifts = [-2.,0.,2.]
    for h in range(3):
        y,z = nod[:,h]
        ratio = np.log(np.where(y>0.,y,np.nan))-np.log(np.where(z>0.,z,np.nan))
        for s in shifts:
            standard.append(np.interp(P+s,P,ratio))
    model = np.stack(standard,axis=1)
    mask = (P>=40)&(P<=2007)&np.isfinite(model.sum(1)+a+b+ea+eb)
    mask &= (a>8.*ea)&(b>8.*eb)&(ea>0.)&(eb>0.)
    design = np.polynomial.legendre.legvander(P/1024.-1.,2)
    for i in ids:
        w,f,ef,g,eg = raw[i].T
        good = mask&np.isfinite(f+g+ef+eg)&(ef>0.)&(eg>0.)&(ef<.25)&(eg<.25)
        good &= (f>8.*ef)&(g>8.*eg)
        for t in targets:
            if .999*w.min()<t<1.001*w.max():
                good &= abs(C*np.log(w/t)-18.)>110.
        if good.sum()<150:
            continue
        def diff(x,y,u,v):
            return np.log(x[good]/y[good])-np.log(u[good]/v[good])
        r = diff(f,g,a,b)
        e = diff(ef,eg,ea,eb)
        for kind,resid in [("flux",r),("error",e),("snr",r-e)]:
            for cut in [0,160]:
                selected = good&(P>=cut)&(P<2048-cut)
                n = selected.sum()
                if n<150:
                    continue
                y = np.zeros(len(P))
                y[good] = np.clip(resid-np.median(resid),-.5,.5)
                z = PROJECT(y*selected,design*selected[:,None],
                            np.where(selected[:,None],model,0.),np.ones(len(P)))
                h = np.array(z["score"])/n
                q = np.array(z["q"])/n
                power = np.sum(np.square(np.array(z["normal_residual"])))/n
                row = dict(epoch=i,order=m,signal=kind,cut=cut,pixels=n,scale=scale,
                           power=power,score=h[4],q=q[4],opposite=-2.*h[4]-q[4],
                           spatial=2.*scale*h[4]-scale**2*q[4])
                for j,width in enumerate((3,6,10)):
                    for k,shift in enumerate(shifts):
                        p = 3*j+k
                        row[f"w{width}_p{int(shift)}"] = 2.*h[p]-q[p]
                yield row


if __name__=="__main__":
    log = pd.read_csv(E+"rrSpring_archive.csv")
    trace = pd.read_csv(E+"rrSlit_trace.csv").set_index(["order","file"])
    targets = pd.read_csv("table4.csv").rest_um.values
    slit = np.load("data/rrSlit.npz")
    pairs = list(matched(log))
    data = {r.Index:(loc,flux) for r,_,_,loc,flux in observations()}
    rows = []
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        for j,m in enumerate(ORDERS):
            spec,bvc,_ = exposures(archive,m)
            s = slit[str(m)]
            for r,ids in pairs:
                loc,flux = data[r.Index]
                scale = trace.at[(m,r.file),"separation"]/np.diff(loc[j,:,0]).item()
                assert max(abs(r.bvc-bvc[ids]))<.1
                for row in evaluate(m,spec,ids,s[r.Index],flux[j],scale,targets):
                    rows.append(dict(visit=r.Index,day=r.civil,**row))
            print(m,len(rows),flush=True)
    pd.DataFrame(rows).to_csv("nod_transfer.csv",index=False,float_format="%.8g")
