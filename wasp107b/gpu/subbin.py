"""Exploratory molecular pattern tests on contrasts orthogonal to all 528 means."""
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from criteria import rate
from forecast import ROOT, read
from noise import chunks
from observations import inputs, matched, Observation, means, total
from power import interval_sample

GAS = ("H2O","CO2","CO","CH4","SO2","NH3","H2S")


def shift(g,x,k):
    # A detector-column placebo, without wrapping lines across gaps.
    y = np.zeros_like(x)
    for chip in (0,1):
        m = g["d"]==chip
        c = g["col"][m]
        assert np.all(np.diff(c)>0)
        y[m] = np.interp(c-k,c,x[m],left=0.,right=0.)
    return y


def calculate(g,f,y,templates,calibration,case,noise,names=GAS):
    use = g["use"]
    c = total(g,noise)
    o = Observation(y,c,g["wave"],mask=use)
    b = means(g,c)
    J = f["uniform_native_jac"]
    design = np.vstack([b.white(b.observe(J)),f["uniform_jac"][-3:]])
    _,s,vt = np.linalg.svd(design,full_matrices=False)
    # Local forecast uncertainty from the means and two scale measurements.
    prior = J@(vt.T/s)
    def contrast(x):
        return o.white(x[use]) - relation@b.white(b.observe(x))
    relation = o.L.T@b.project[:,use].T
    relation = b.white(relation.T).T
    U = contrast(prior)
    def inverse(z):
        return z-U@np.linalg.solve(np.eye(U.shape[1])+U.T@U,U.T@z)
    T = contrast(templates)
    D = contrast(calibration)
    columns = []
    labels = []
    assert len(names)==templates.shape[1]
    for i,k in enumerate(names):
        # Fit all other gas patterns and four calibration derivatives freely.
        rest = np.column_stack([np.delete(T,i,axis=1),D])
        winv = inverse(rest)
        def project(x):
            a = inverse(contrast(x))
            return a-winv@np.linalg.solve(rest.T@winv,rest.T@a)
        v = templates[:,i]
        batch = {"center":v}
        if case=="shape" and noise=="correlated" and i<5:
            for n in range(-25,26):
                if n:
                    batch["lag"+str(n)] = shift(g,v,n)
            for label,mask in (("strict",matched(g,.99)[1]),("guard",~g["guard"]),
                               ("NRS1",~g["d"]),("NRS2",g["d"])):
                batch[label] = v*mask
        probes = np.column_stack(list(batch.values()))
        a = project(probes)
        w = np.zeros_like(probes)
        from scipy.linalg import solve_triangular
        w[use] = solve_triangular(o.L.T,a,lower=False)
        w -= b.project.T@solve_triangular(b.L.T,relation.T@a,lower=False)
        strength = np.sqrt(np.sum(w*probes,axis=0))
        assert np.min(strength)>1.e-7
        columns.append(w/strength)
        labels.extend([(k,name,i) for name in batch])
    weights = np.column_stack(columns)
    np.testing.assert_allclose((c@weights).T@b.project.T,0.,atol=1.e-7)
    np.testing.assert_allclose(weights.T@calibration,0.,atol=1.e-7)
    qr = weights.T@prior
    cov = weights.T@c@weights + qr@qr.T
    np.testing.assert_allclose(np.diag(cov),1.,atol=1.e-7)
    z = weights.T@(y-f["uniform_y"])
    h = weights.T@templates
    scores = np.load("work/noise2/scores.npz")["score"]
    empirical = weights.T@scores
    shared = weights.T@g["shared"]
    extra = np.sum(qr**2,axis=1)+np.sum(shared**2,axis=1)
    extra += np.sum(weights*((c-g["cov"])@weights),axis=0)
    time = np.array([np.sqrt(np.sum(chunks(empirical,n)**2,axis=1)+extra) for n in (1,10,20,40,80)])
    results = {k:{} for k in names}
    for j,(key,label,i) in enumerate(labels):
        q = h[j,i]
        score = z[j]+q
        row = dict(z=score,expected=q,tail=ndtr(-score),time_factor=time[:,j].tolist())
        if label=="center":
            row.update(amplitude=score/q,sd=1./q)
        results[key][label] = row
    return results,cov,weights,labels


def run():
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    y = np.load(ROOT/"score/released.npy")
    f = read("isoMeans/fits.npz")
    layers = read("isoLayers/jacobian.npz")
    cal = read("calibrated/calibration.npz")
    optics = np.column_stack([cal[a][:,0]-cal[b][:,0] for a,b in
                              (("plus","minus"),("red","blue"),("wide","narrow"),("cool","hot"))])
    fixed = np.column_stack([layers["omit_"+k] for k in GAS])
    refit = np.column_stack([f["uniform_y"]-f["no"+k+"_y"] for k in GAS])
    smooth = np.zeros_like(fixed)
    for i,v in enumerate(fixed.T):
        for d in (0,1):
            mask = g["d"]==d
            cells = (g["bwave"]>3.77)==d
            smooth[mask,i] = np.interp(g["wave"][mask],g["bwave"][cells],(g["b"]@v)[cells])
    report,metrics = {},{}
    for case,templates in (("shape",fixed-smooth),("fixed",fixed),("refit",refit)):
        for noise in (("correlated","formal","base","ld","broad") if case=="shape" else ("correlated",)):
            key = case+"_"+noise
            result,cov,w,labels = calculate(g,f,y,templates,optics,case,noise)
            print(key,[(k,round(v["center"]["z"],3)) for k,v in result.items()],flush=True)
            if key=="shape_correlated":
                sim = interval_sample(cov,100000,np.random.default_rng(1075510))
                maximum = np.max(abs(sim),axis=1)
                for gas,values in result.items():
                    z = values["center"]["z"]
                    values["center"]["max_tail"] = rate(maximum>=abs(z))
                    metrics[gas] = dict(value=z,unit="standard deviations")
                np.savez(out.with_name("contrasts.npz"),weights=w,covariance=cov,labels=labels,
                         templates=templates,maximum=maximum)
            report[key] = result
    count = sum(len(group) for trial in report.values() for group in trial.values())
    for trial in report.values():
        for group in trial.values():
            for row in group.values():
                row["bonferroni"] = min(1.,2.*count*ndtr(-abs(row["z"])/max(1.,max(row["time_factor"]))))
    out.with_name("subbin.json").write_text(json.dumps(dict(count=count,tests=report),indent=2))
    out.write_text(json.dumps(dict(summary="Position and amplitude checks conditioned on the 528 means. Exploratory after G395H release.",
                                   metrics=metrics)))


if __name__=="__main__":
    run()
