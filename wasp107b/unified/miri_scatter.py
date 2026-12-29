"""Check unusually low scatter across MIRI windows in the shared fits."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from orthramp import factorize
from scipy.linalg import block_diag
from scipy.stats import chi2, multivariate_normal

from diagnose import deleted_blocks, profile, joint_check
from omnibus import simultaneous, selected, U
from passbands import arrays

WIDTHS = (13,7,20)
TAGS = {"uScaleRefits":["CS2+loss285+limited"],"uWeakRetry":["ppb30","off"],
        "uCSMethane":["CS2-deep-4-300@30","CS2-deep-4-300@0"]}


def read(job,name):
    return json.loads((U/job/(name+".json")).read_text())


def scan(chol,x,rows,values,w,n):
    """Use the MIRI rows of the same OrthRAMP residual projection as deleted_blocks."""
    op = factorize(x,cholesky=chol)
    m = len(rows)
    e = np.zeros((len(x),m))
    e[rows,np.arange(m)] = 1.
    a = np.asarray(op.apply(e))
    measured = (a.T@np.asarray(op.apply(values))).T
    rng = np.random.default_rng(732070)
    # A free stellar fraction on this visit can remove one direction.
    root = np.linalg.qr(a,mode="r")
    np.testing.assert_allclose(root.T@root,a.T@a,atol=1.e-12)
    sims = rng.normal(size=(n,m))@root
    score = np.vstack((measured,sims))
    q,gap = [],[]
    for width in WIDTHS:
        groups = np.lib.stride_tricks.sliding_window_view(np.arange(m),width)
        preds = deleted_blocks(values[:,0],x,chol,rows[groups])
        # Each prediction covariance turns projected scores into deletion errors.
        costs = []
        for g,p in zip(groups,preds,strict=True):
            np.testing.assert_allclose(p.covariance@measured[0,g],p.error,atol=1.e-6)
            z = score[:,g]@np.linalg.cholesky(p.covariance)
            d = (z*z).sum(1)
            np.testing.assert_allclose(d[0],p.chi2,atol=1.e-7)
            costs.append(d)
        d = np.array(costs)
        q.extend((d.min(0),d.max(0)))
        ratio = d[width:]/d[:-width]
        gap.extend((q[-1]/q[-2],np.maximum(ratio,1./ratio).max(0)))
        if width==13:
            i, = np.flatnonzero((w>=8.)&(w<=10.))[:1]
            np.testing.assert_array_equal(np.flatnonzero((w>=8.)&(w<=10.)),groups[i])
            band = d[i]
            top = [(w[g[0]],w[g[-1]])for g in groups[d[:,:len(measured)].argmax(0)]]
            loc = [(w[g[0]],w[g[-1]])for g in groups[d[:,:len(measured)].argmin(0)]]
            p = [.001,.05,.95]
            assert np.all(abs(np.quantile(band[len(measured):],p)-chi2.ppf(p,13))<[.48,.18,.35])
    table = np.stack(q,axis=1)
    gap = np.stack(gap,axis=1)
    for j in range(len(measured)):
        sim = np.vstack((table[j],table[len(measured):]))
        result = simultaneous(sim,["lower","upper"]*3)
        comparisons = np.vstack((gap[j],gap[len(measured):]))
        test = simultaneous(comparisons)
        ratio = dict(observed=gap[j].tolist(),marginal=test.marginal.tolist(),
              anywhere=simultaneous(comparisons[:,::2]).global_p,
              adjacent=simultaneous(comparisons[:,1::2]).global_p,joint=test.global_p)
        yield dict(ratio=ratio,q=band[j],lower=chi2.cdf(band[j],13),where=loc[j],highest=top[j],maximum=table[j,1],
            minimum=table[j,0],placed=(1+np.sum(sim[1:,0]<=band[j]))/(1+n),
            marginal=result.marginal.tolist(),adjusted=result.adjusted.tolist(),
            joint=result.global_p)


def run(n):
    obs = selected("Three-full")
    rows = obs.rows["MIRI"]
    w = obs.wave[rows]
    err = arrays()[-1]["MIRI"][2]
    nominal = obs.obs["MIRI"].cov
    target = (w>=8.)&(w<=10.)
    prev = read("uMiePred","predictions")
    linear = read("uMieScaleRefitsBands","checks")
    cases = [(j,"noiseThree-full"+s) for j,tags in TAGS.items() for s in tags]
    cases += [("uMieGap",k)for k in prev]
    spectra = {}
    for j,k in cases:
        with np.load(U/j/"fits.npz") as f:
            assert str(f[k+"_best"])==k+"_510"
            spectra[j+"/"+k] = obs.data[rows]-f[k+"_510_y"][obs.ix["MIRI"]]
    y = np.stack(list(spectra.values()),axis=1)
    report = {}
    for law,drop in (("Three",False),("Floor",True),("Tail",w<=10.5),("Band",target)):
        cov = nominal-np.diag(err**2*drop)
        held = deleted_blocks(y[:,0],np.zeros((58,0)),np.linalg.cholesky(cov),[np.flatnonzero(target)])[0]
        scores = scan(np.linalg.cholesky(cov),np.zeros((58,0)),np.arange(58),y,w,n)
        for key,r in zip(spectra,scores,strict=True):
            v = spectra[key]
            total = multivariate_normal.logpdf(v,cov=cov)
            rest = multivariate_normal.logpdf(v[~target],cov=cov[~target][:,~target])
            norm = multivariate_normal.logpdf(np.zeros(13),cov=held.covariance)
            np.testing.assert_allclose(norm-r["q"]/2,total-rest,atol=1.e-7)
            if law=="Three" and key.startswith("uMieGap/"):
                f = prev[key.split("/")[1]]["fixed"]["MIRI"]
                np.testing.assert_allclose([r["q"],total-rest],[f["q"],f["logp"]],atol=1.e-6)
            report[law+"/"+key] = dict(r,whole=total,rest=rest,band=total-rest)
        print(law,len(report),flush=True)
    chol = block_diag(*(o.L for o in obs.obs.values()),np.eye(2))
    for j,k in cases:
        if j=="uMieGap":
            continue
        d,f,g = profile(j,k,obs)
        label,z,u,_,_ = joint_check.basis(d,f,k)
        np.testing.assert_allclose(z@z,g["cost"],atol=1.e-6)
        r, = scan(chol,chol@u,rows,(chol@z)[:,None],w,n)
        if j=="uScaleRefits":
            np.testing.assert_allclose(r["q"],linear[k]["delete"]["silicate"]["q"],atol=1.e-6)
        report["local/"+j+"/"+k] = r
        print(label,r["lower"],r["placed"],r["joint"],flush=True)
    out = Path(os.environ["MCEG_RESULT"])
    out.with_name("scatter.json").write_text(json.dumps(report,allow_nan=False))
    out.write_text(json.dumps(dict(summary=f"Conditional MIRI scatter on spent spectra with {n} simulations. The lower and upper tails share each realization.")))


if __name__=="__main__":
    run(int(sys.argv[1]))
