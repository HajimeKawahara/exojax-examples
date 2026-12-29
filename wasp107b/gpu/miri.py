"""Post-test stress of the MIRI discrepancy on the same transit."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky,solve_triangular
from scipy.stats import t

from forecast import ROOT,read
from transport import K,continuum,kernels,remove
from visits import rebin,select


def spectra(extended=False):
    w = read("visitArchive/released.npz")
    if extended:
        from io import BytesIO
        raw = np.loadtxt(BytesIO(w["MIRI_primary_source"].tobytes()))
        np.testing.assert_allclose(raw[:,1],.075)
        keep = (raw[:,0]>=5.55)&(raw[:,0]<=11.80)
        x = raw[keep]
        edges = x[:,0]+np.array([[-.075125],[.075125]])
        np.testing.assert_allclose(edges[:,:22],w["MIRI_primary_edges"])
        np.testing.assert_allclose(1.e6*x[:22,2],w["MIRI_primary_depth"])
        yield "Welbanks",edges,1.e6*x[:,2],1.e6*x[:,3]
    else:
        yield "Welbanks",*(w["MIRI_primary_"+k] for k in ("edges","depth","error"))
    table = read("dyrek/table.npz")
    for k in ("Eureka","CASCADe","TEATRO"):
        e = table["edges"]
        x = e.mean(0)
        keep = (x>=5.55)&(x<=(11.80 if extended else 8.90))
        yield k,e[:,keep],*table[k][keep].T


def stress(w,y,s,u,a,b,degree=2):
    # Retain the original weights except for the minimum change to remove
    # the continuum on a rounded grid, another polynomial or a deletion.
    x = continuum(w,degree)
    h = remove(x,u)
    h *= 2./np.sum(abs(h))
    np.testing.assert_allclose(h@x,0.,atol=1.e-10)
    delta = h@y-max(h@a)
    out = dict(contrast=h@y,gap=delta,largest=max(h@a),free=max(h@b),
               required_sd=delta/K,arbitrary_sd=1.25*(abs(h)@s))
    for label,C in kernels(s).items():
        L = cholesky(C,lower=True)
        white = lambda y:solve_triangular(L,y,lower=True)
        # Remove the statistic as well as continuum and model directions.
        design = np.column_stack([white(x),white(a-a[:,:1]),white(b-a[:,:1]),L.T@h])
        v,d,_ = np.linalg.svd(design,full_matrices=False)
        v = v[:,d>d[0]*1.e-10]
        z = white(y-a[:,0])
        r = z-v@(v.T@z)
        df = len(z)-v.shape[1]
        sigma = np.linalg.norm(L.T@h)
        row = dict(sd=sigma,z=delta/sigma,df=df)
        if df>0:
            scale = np.linalg.norm(r)/np.sqrt(df)
            row.update(scale=scale,student=delta/(scale*sigma),upper=t.sf(delta/(scale*sigma),df))
        out[label] = row
    return out


def run():
    dest = Path(os.environ["MCEG_RESULT"])
    fit = read("regMIRI/predictions.npz")
    h = read("reportedAxes/weights.npz")["MIRI_weights"]
    summary = json.loads((ROOT/"visitArchive/scores.json").read_text())["MIRI"]["primary"]
    result,metrics = {},{}
    for label,e,y,s in spectra():
        w = e.mean(0)
        a,b = select(fit,summary["pair"],e)
        assert len(h)==len(w)==22
        def subset(keep):
            return stress(w[keep],y[keep],s[keep],h[keep],a[keep],b[keep])
        base = stress(w,y,s,h,a,b)
        row = result[label] = dict(baseline=base)
        if label=="Welbanks":
            np.testing.assert_allclose(base["contrast"],summary["stats"][0]*summary["ppm_factor"][0])
            np.testing.assert_allclose(base["largest"]+base["correlated"]["sd"]*K,
                                       summary["limit"][0]*summary["ppm_factor"][0])
        for degree in (3,4):
            row["degree"+str(degree)] = stress(w,y,s,h,a,b,degree)
        row["delete_one"] = [subset(np.arange(len(w))!=i) for i in range(len(w))]
        for first,last in ((6.35,6.8),(7.1,7.8),(8.4,8.9)):
            row["drop"+str(first)] = subset((w<first)|(w>last))
        q = rebin(fit,e)
        z = remove(continuum(w,2)/s[:,None],np.column_stack([y,q[:,:,0]])/s[:,None])*s[:,None]
        r = z[:,:1]-z[:,1:]
        row["visits"] = {key:dict(q=np.sum((x/s)**2),contribution=(h*x).tolist()) for key,x in zip(fit["names"],r.T)}
        metrics[label] = dict(value=base["gap"],unit="ppm")
        print(label,base["contrast"],base["gap"],base["correlated"],flush=True)
    dest.with_name("check.json").write_text(json.dumps(result,indent=2))
    dest.write_text(json.dumps(dict(summary="Sensitivity of the signed MIRI forecast to reduction, noise scale, continuum and channel leverage. One spent visit.",
                                   metrics=metrics)))


def mixture():
    """Bound the best MIRI fit allowing arbitrary mixtures of tested spectra."""
    from scipy.optimize import nnls
    from scipy.stats import chi2

    out = Path(os.environ["MCEG_RESULT"])
    _,e,y,s = next(spectra())
    d = read("sulfurSweep/depths.npz")
    spectra_set = np.column_stack([d[k] for k in ("long","star","red","blue","blur","sharp")])
    w = e.mean(0)
    x = continuum(w,2)
    h = read("reportedAxes/weights.npz")["MIRI_weights"]
    np.testing.assert_allclose(h@x,0.,atol=1.e-10)

    def bounds(r,df):
        # A feasible mixture gives an upper bound. Projection on any
        # unit vector gives a lower bound for every convex combination.
        a = np.vstack([r,np.full(r.shape[1],1.e3)])
        weights = nnls(a,np.r_[np.zeros(len(r)),1.e3],maxiter=100*r.shape[1])[0]
        weights /= weights.sum()
        v = r@weights
        hi = np.linalg.norm(v)
        lo = max(0.,min((v/hi)@r))
        assert hi-lo<1.e-4
        return dict(lower=lo**2,upper=hi**2,df=df,tail_upper=chi2.sf(lo**2,df),
                    weights={str(i):u for i,u in enumerate(weights) if u>1.e-8})

    rows,metrics = {},{}
    for law,cov in kernels(s).items():
        l = cholesky(cov,lower=True)
        def white(z):
            return solve_triangular(l,z,lower=True)
        q = white(x)
        r = remove(q,white(y[:,None]-spectra_set))
        df = len(w)-q.shape[1]
        side = remove((l.T@h)[:,None],r)
        row = rows[law] = dict(full=bounds(r,df),orthogonal=bounds(side,df-1))
        # Removing the whitened unit impulse freely adjusts one channel.
        u = remove(q,white(np.eye(len(y))))
        opts = [bounds(remove(v[:,None],r),df-1) for v in u.T]
        i = np.argmin([v["lower"] for v in opts])
        row["one_channel"] = dict(um=w[i],**opts[i])
        metrics[law] = dict(value=row["orthogonal"]["tail_upper"],unit="upper tail")
        print(law,[(k,round(v["lower"],3),v["tail_upper"]) for k,v in row.items()],w[i])
    out.with_name("bounds.json").write_text(json.dumps(rows,indent=2))
    out.write_text(json.dumps(dict(summary="Fixed G395H chemistry and all mixtures of the sulfur and optical sensitivity cases. Exploratory MIRI residual bounds.",metrics=metrics)))


if __name__=="__main__":
    mixture() if sys.argv[1:]==["mixture"] else run()
