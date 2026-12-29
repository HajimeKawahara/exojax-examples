"""Use F322W2 outside the disputed band to predict uncertainties inside it."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp, softmax

from band_forecast import U, visit, selected, summarize, estimate
from cross import noises
from observations import Observation
from passbands import Sample

KEY = "F322W2"
CUTS = dict(blue=(3.17,3.23),peak=(3.28,3.36),red=(3.38,3.44))


def predict(y,ix,v):
    w = v.wave
    whole = (w>=3.11)&(w<=3.48)
    train = np.flatnonzero(~whole)
    keep = Observation(v.data,v.cov,w,mask=~whole)
    t = visit(y,ix,keep)[0]
    cdf = []
    for lo,hi in CUTS.values():
        withheld = (w>=lo)&(w<=hi)
        assert withheld.any() and np.all(~withheld|whole)
        take = np.r_[train,np.flatnonzero(withheld)]
        obs = Observation(v.data[take],v.cov[np.ix_(take,take)],w[take])
        z,d = visit(y,ix[take],obs,withheld[take])
        np.testing.assert_allclose(z,t,atol=1.e-7,rtol=1.e-10)
        cdf.append(d)
    return np.c_[t-keep.logdet/2,visit(y,ix,v)[0]-v.logdet/2],np.column_stack(cdf),int(whole.sum())


def conditions(a,variant,double):
    s = Sample(level="poly",camera=variant,subset=[KEY])
    obs = s.obs[KEY]
    ix = s.ix[KEY]
    assert obs.mask.all()
    x = s.design[KEY]
    grid,points,tails = [],[],[]
    err = tuple(np.sqrt(obs.cov.diagonal()))
    def cases():
        if not double:
            for rule in ("reported","white","rbf"):
                for amp,length,root in noises(err,rule):
                    yield amp,length,root@root.T
        else:
            noise = {(a,b):r@r.T for a,b,r in noises(err,"rbf")}
            diag = np.diag(np.square(err))
            for large in (0.,.5,1.,2.):
                for small in (0.,.5,1.,2.):
                    yield large,small,noise.get((large,8.),diag)+noise.get((small,3.),diag)-diag
    for amp,length,r in cases():
        c = r+300.**2*(x@x.T)
        v = Observation(obs.data,c,obs.wave)
        q,t,n = predict(a["y"],ix,v)
        if not variant:
            b = 0. if double else 8.
            for label,values in zip(("Quoted","Edge","Mix"),((0.,0.),(.5,b),(1.,b))):
                if (amp,length)==values:
                    old = selected(label)
                    ref = old.obs[KEY]
                    np.testing.assert_array_equal(old.ix[KEY],ix)
                    np.testing.assert_allclose(c,ref.cov,atol=1.e-8,rtol=1.e-12)
                    np.testing.assert_allclose(q[:,1],visit(a["y"],ix,ref)[0]-ref.logdet/2,atol=1.e-7)
        grid.append([amp,length])
        points.append(q)
        tails.append(t)
        print(variant or "primary",amp,length,n,flush=True)
    return grid,np.stack(points,axis=1),np.stack(tails,axis=1),n


def analyze(x,tail,pi,prior,n):
    m = x+np.log(prior)[None,:,None,None]
    totals = logsumexp(m,axis=1)
    s = summarize(totals.reshape(len(x),-1))
    _,cov = estimate(totals.reshape(len(x),-1)+np.log(pi[:,None]),pi)
    z = s.log_z.reshape(2,-1)
    weights = np.exp(m[:,:,0]-z[0])
    per = weights.sum(0)
    np.testing.assert_allclose(per.sum(0),1.,atol=1.e-8)
    depth = np.einsum("ijk,ijn->kn",weights,tail)
    return dict(conditional=(z[1]-z[0]-.5*n*np.log(2.*np.pi)).tolist(),
          probabilities=per.T.tolist(),percentiles=depth.tolist(),log_z=z.tolist(),
          ess=s.ess.reshape(2,-1).tolist(),peak=s.peak.reshape(2,-1).tolist(),
          sd=np.sqrt(cov.diagonal()).reshape(2,-1).tolist())


def run(source,variants="primary,Pegasus,tshirt",model="single"):
    double = model=="double"
    anchor = 0. if double else 8.
    out = Path(os.environ["MCEG_RESULT"])
    ref = json.loads((U/source/"reference.json").read_text())
    data = dict(np.load(U/source/"draws.npz"))
    pi = data["pi"][data["take"]]
    edge = selected("Edge")
    base = visit(data["y"],edge.ix[KEY],edge.obs[KEY])[0]
    mass = data["lw"]+ref["log_z"]
    ids = [0,1,2,9]
    prior_rows = mass[:,ids]-base[:,None]
    result = {}
    for tag in variants.split(","):
        grid,ll,tail,n = conditions(data,"" if tag=="primary" else tag,double)
        assert len(grid)==(16 if double else 17)
        x = prior_rows[:,None,None,:]+ll[:,:,:,None]
        p = np.ones(len(grid))/len(grid)
        # Half the prior on the original Mix law, half uniform.
        q = .5*p
        q[grid.index([1.,anchor])] += .5
        records = {"flat":analyze(x,tail,pi,p,n),"mix":analyze(x,tail,pi,q,n)}
        if tag=="primary":
            i = grid.index([.5,anchor])
            np.testing.assert_allclose(x[:,i,1]+edge.obs[KEY].logdet/2,mass[:,ids],atol=1.e-7)
        for i,(amp,scale) in enumerate(grid):
            records[f"{amp:g}/{scale:g}"] = analyze(x[:,i:i+1],tail[:,i:i+1],pi,np.ones(1),n)
        result[tag] = dict(grid=grid,n=n,records=records)
        out.with_name("calibration.json").write_text(json.dumps(dict(data=result,
            source=source,model=model,views=["native","means","sing","full"],windows=list(CUTS))))
    out.write_text(json.dumps(dict(summary="Camera uncertainty inferred outside 3.11 to 3.48 microns. Normalize and predict the removed rows within each separate extraction. Same transits.")))


if __name__=="__main__":
    run(*sys.argv[1:])
