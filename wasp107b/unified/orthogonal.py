"""Reuse the line and detector directions in the conditional G395H likelihood."""
import numpy as np
from orthramp import factorize

from passbands import ROOT, U
from methods.contrast_update.contrasts import directions


def clean(obs,op):
    raw = np.load(U/"uSOshape/spectra.npz")
    cal = np.load(ROOT/"calibrated/calibration.npz")
    w,t = obs.wave,op.T
    inst = np.column_stack([cal[a][:,0]-cal[b][:,0] for a,b in
                           (("plus","minus"),("red","blue"),("wide","narrow"),("cool","hot"))])
    design = np.c_[np.ones_like(w),w,w>3.77,(w>3.77)*w,inst[obs.mask]]
    signals = raw["signals"][obs.mask]
    nuisance,gas = t@design,t@signals
    picks = [2,3,7]
    names = list(raw["names"])
    assert [names[i] for i in picks]==["CO","CH4","CS2"]

    def project(a,x):
        fit = factorize(x,noise_std=np.ones(op.rank))
        r = np.asarray(fit.adjoint(fit.apply(a)))
        unit = r/np.linalg.norm(r,axis=0)
        np.testing.assert_allclose((x/np.linalg.norm(x,axis=0)).T@unit,0.,atol=1.e-8)
        np.testing.assert_allclose((r*a).sum(0),(r*r).sum(0),rtol=1.e-7)
        return unit.T@t,(r*r).sum(0)/(a*a).sum(0)

    g,s = project(gas,nuisance)
    basis = [g]
    retained = dict(zip(names,s))
    for j in picks:
        h,f = project(gas[:,j],np.column_stack((nuisance,np.delete(gas,j,axis=1))))
        names.append(names[j]+"Only")
        basis.append(h)
        retained[names[-1]] = f
    basis.append(directions(t,design.T))
    names += ["level","slope","step","redSlope","centroid","velocity","width","light"]
    W = np.vstack(basis)
    c = W@obs.cov@W.T
    np.testing.assert_allclose(np.diag(c),1.,atol=1.e-8)
    np.testing.assert_allclose(c[:11,11:],0.,atol=1.e-8)
    np.testing.assert_allclose(W@obs.cov@op.bins.T,0.,atol=1.e-7)
    sets = {k:[i] for i,k in enumerate(names)}
    cal = list(range(11,19))
    sets.update(lines=list(range(8)),cal=cal,joint=cal+list(range(8)))
    for j in picks:
        sets["cal"+names[j]] = cal+[j]
    return names,W,(c+c.T)/2,sets,retained


def line_pairs(obs,extra,V,c):
    r = np.linalg.inv(c[:8,:8])
    W = r@V[:8]/np.sqrt(np.diag(r))[:,None]
    np.testing.assert_allclose(W[[2,3,7]],V[8:11],atol=1.e-8)
    names = [s+"Only" for s in extra[:8]]
    for i,j in zip(*np.triu_indices(8,1)):
        for sign in (-1,1):
            h = W[i]+sign*W[j]
            W = np.vstack([W,h/np.sqrt(h@obs.cov@h)])
            names.append(extra[i]+("-" if sign<0 else "+")+extra[j])
    assert len(names)==len(W)==64
    np.testing.assert_allclose(np.diag(W@obs.cov@W.T),1.,atol=1.e-8)
    return names,W
