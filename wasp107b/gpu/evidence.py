"""Separate evidences from a common importance proposal. No transit is counted twice."""
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.special import ndtr,ndtri,logsumexp

sys.path.insert(0,str(next(Path("work/gpu/sampler").glob("nautilus_sampler-1.0.6-*.whl"))))
from nautilus import Sampler

LABELS = ["means","native","FIREFLy","overlap","strictMeans","strictNative","strictFire","all",
          "gridMeans","gridNative","gridFire"]
FITS = ["isoMeans","isoNative","singFits","coverage","pairedMeans","pairedNative","singFits","isoAll"]
PREFIX = ["","","sing_","overlap_","strict_","strict_","singStrict_",""]


def integrate(prior,evaluate,reference,dim,live,seed,goal,checkpoint=None,limit=np.inf,restart=None):
    # Each term has a fixed arbitrary additive shift for sampling efficiency.
    # Save all of them to undo the shifts and split the integrals exactly.
    start = time.monotonic()
    calls = 0
    def target(p):
        nonlocal calls
        ll,marks = evaluate(p)
        vals = ll+reference
        calls += 1
        if calls%1000==0:
            print("Evaluations",calls,"time",round(time.monotonic()-start,1),flush=True)
        return (float(logsumexp(vals)),*vals,*marks)
    if restart:
        assert checkpoint and not checkpoint.exists()
        shutil.copyfile(restart,checkpoint)
    sampler = Sampler(prior,target,n_dim=dim,n_live=live,n_batch=100,seed=seed,
                      filepath=checkpoint,resume=bool(restart))
    restored = calls = int(sampler.n_like)
    if restart:
        assert restored>0
        saved,_,ll,marks = sampler.posterior(return_blobs=True)
        assert sum(sampler.shell_n)==len(saved)
        # Recompute the target, every shifted likelihood and every auxiliary
        # contrast at points distributed across the saved shells.
        for k in np.linspace(0,len(saved)-1,15,dtype=int):
            old = np.r_[ll[k],list(marks[k])]
            np.testing.assert_allclose(target(saved[k]),old,atol=1.e-6,rtol=1.e-10)
        calls = restored
        print("Resume verified at",calls,"evaluations",flush=True)
    done = sampler.run(f_live=.005,n_eff=goal,discard_exploration=True,n_like_max=limit)
    assert sampler.explored and np.all(sampler.shell_n>0)
    assert (done and sampler.n_eff>=goal) or sampler.n_like>=limit
    p,lw,lp,blobs = sampler.posterior(return_blobs=True)
    values = np.stack([blobs[n] for n in blobs.dtype.names],axis=1)
    terms,marks = values[:,:len(reference)],values[:,len(reference):]
    np.testing.assert_allclose(logsumexp(terms,axis=1),lp,atol=1.e-9)
    raw = lw[:,None]+terms-lp[:,None]
    part = logsumexp(raw,axis=0)
    np.testing.assert_allclose(logsumexp(part),0.,atol=1.e-9)
    assert calls==sampler.n_like
    return p,raw-part,sampler.log_z+part-reference,marks,dict(calls=calls,restored=restored,live=live,seed=seed,
            n_eff=sampler.n_eff,exploration_threshold=.005,share=np.exp(part).tolist(),
            goal_met=bool(done),limit=None if np.isinf(limit) else int(limit))


def fixture():
    # Different scales, a small secondary peak and different constant terms.
    mu = np.array([[.2,.3,.4],[.7,.8,.6],[.21,.3,.43]])
    scale = np.array([.04,.07,.05])
    def f(q):
        return -.5*((q-mu)**2).sum(1)/scale**2-np.arange(3)*600.,np.tile(q,10)
    z = np.log(np.sqrt(2.*np.pi)*scale[:,None]*(ndtr((1.-mu)/scale[:,None])-ndtr(-mu/scale[:,None]))).sum(1)
    shift = np.arange(3)*600.
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as tmp:
        source = Path(tmp)/"original.h5"
        *_,initial = integrate(lambda u:u,f,shift,3,200,107409,1,source)
        p,w,est,marks,info = integrate(lambda u:u,f,shift,3,200,107409,2000,
                                      Path(tmp)/"continued.h5",restart=source)
    assert info["calls"]>info["restored"]==initial["calls"]
    np.testing.assert_allclose(marks,np.tile(p,(1,10)))
    print("Log evidence errors",est+shift-z,"ESS",1./np.exp(2.*w).sum(0),info,flush=True)
    np.testing.assert_allclose(est+shift,z,rtol=0.,atol=.14)
    if "MCEG_RESULT" in os.environ:
        out = Path(os.environ["MCEG_RESULT"])
        info.update(errors=(est+shift-z).tolist())
        out.with_name("fixture.json").write_text(json.dumps(info,indent=2))
        out.write_text(json.dumps(dict(summary="Three analytic Gaussian integrals recovered with a shared proposal.",
               metrics=dict(max_error=dict(value=max(abs(est+shift-z)),unit="nat")))))


def run(tag,live,seed,goal,pilot=None,limit="inf",resume=None):
    import jax
    import jax.numpy as jnp
    from detector import response,sample
    from forecast import ROOT,read
    from isotopes import load_iso
    from model import START,SCALE,LOW,HIGH
    from observations import Observation,inputs,matched,means,total
    from refits import extraction
    from predictive import directions

    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    g,public = inputs(),read("singData/public.npz")
    y = np.load(ROOT/"score/released.npy")
    c = total(g,"correlated")
    axes,names,origin = directions(g,c)
    b,col = matched(g,.99)
    full = extraction(public,"sing")
    mask = np.isin(np.arange(len(full.data)),g["bin_index"])
    obs = [means(g,c),Observation(y,c,g["wave"],mask=g["use"]),full,
           Observation(full.data,full.cov,full.wave,mask=mask),means(g,c,b),
           Observation(y,c,g["wave"],mask=col),extraction(public,"singStrict"),Observation(y,c,g["wave"])]
    selected = [0,0,1,1,0,0,1,0]
    art,_,high,_ = load_iso()
    base = read("responseA/detector.npz")
    op = [(base["start"],base["weights"]),response(np.asarray(art.nu_grid),g,
          public=(public["wave"],public["width"]),order=16)]
    op = [(jnp.asarray(s),jnp.asarray(w)) for s,w in op]
    ref = read("isoMeans/fits.npz")
    free,f = ref[tag+"_free"],ref[tag+"_f"]
    gas = free[(free>=3)&(free<10)]
    # Transport a fixed numerical displacement measured at the optimum.
    # The primary likelihood uses the original spectra unchanged.
    shifts = []
    audit = json.loads((ROOT/"gridReview/changes.json").read_text())
    for j,path in enumerate(("superfineIso/depths.npz","directNative/direct.npz","directSing/direct.npz")):
        with np.load(ROOT/FITS[j]/"fits.npz") as table:
            delta = read(path)[tag]-table[PREFIX[j]+tag+"_y"]
            shifts.append(obs[j].white(obs[j].observe(delta)))
    # Apply the fixed Cholesky solves and the conditional projections on device.
    # The archived scalar likelihood checks below exercise both sampling grids.
    white = [jnp.asarray(o.white(np.eye(len(o.data)))) for o in obs]
    view = [jnp.asarray(o.project.toarray()) if o.project is not None
            else jnp.asarray(np.flatnonzero(o.mask)) for o in obs]
    @jax.jit
    def forward(p,a):
        spec = high(p,a)
        d = tuple(sample(s,w,spec) for s,w in op)
        r = [w@(o.data-(v@d[j] if v.ndim==2 else d[j][v]))
             for w,v,j,o in zip(white,view,selected,obs)]
        r.extend(r[j]-delta for j,delta in enumerate(shifts))
        return -.5*jnp.stack([v@v for v in r]),jnp.asarray(axes)@d[0]-origin
    def evaluate(p):
        if np.sum(10.**p[gas])>.75:
            return np.full(len(LABELS),-1.e30),np.zeros(len(axes))
        return tuple(map(np.asarray,forward(p,f)))
    reference,extra = [],[]
    for i,(folder,k) in enumerate(zip(FITS,PREFIX)):
        with np.load(ROOT/folder/"fits.npz") as table:
            p = table[k+tag+"_p"]
            v = table[k+tag+"_chi"].item()*.5
            costs = -evaluate(p)[0]
            np.testing.assert_allclose(costs[i],v,rtol=1.e-9)
            reference.append(v)
            if i<3:
                extra.append(costs[len(obs)+i])
                q = 2.*extra[-1]+table[k+tag+"_penalty"]
                np.testing.assert_allclose(q,audit[folder][tag]["direct"],rtol=1.e-9)
    reference.extend(extra)
    print("Fit check",tag,reference,flush=True)
    shift = np.zeros(len(reference))
    if pilot:
        filename = "proposal.json" if pilot=="pilot" else "integrals.json"
        previous = json.loads((ROOT/pilot/filename).read_text())
        assert previous["labels"]==LABELS
        shift = np.array(previous["proposal_shift"])
        if pilot!="pilot":
            assert previous["model"]==tag
            # Rebalance without changing the integrals. Limit the impact of rare draws.
            share = np.array(previous["share"])
            shift += np.clip(np.round(-np.log(share*len(shift))),-2.,2.)
        reference = np.asarray(reference)+shift
        print("Proposal shifts",shift,flush=True)
    def prior(u):
        p = START.copy()
        p[free] = LOW[free]+u*(HIGH-LOW)[free]
        p[10:12] = START[10:12]+SCALE[10:12]*ndtri(ndtr(-5.)+u[-2:]*(ndtr(5.)-ndtr(-5.)))
        return p
    restart = None
    if resume:
        from trial import STORE,digest
        source = ROOT/resume
        restart = source/"sampling.h5"
        rec = STORE/"trials"/(source/"ticket").read_text().split(".")[0]
        start = json.loads((rec/"start.json").read_text())
        end = json.loads((rec/"finish.json").read_text())
        assert end["execution"]=="interrupted" and end["input_check"]=="matched"
        assert end["start_sha256"]==digest(rec/"start.json")
        assert end["outputs"][str(restart)]==digest(restart)
        assert ("gpu/evidence.py "+tag+" "+live+" "+seed+" "+goal+" "+pilot+" "+limit) in start["command"]
    p,w,logz,marks,info = integrate(prior,evaluate,np.array(reference),len(free),int(live),int(seed),
                              int(goal),out.with_name("sampling.h5"),float(limit),restart)
    np.savez(out.with_name("posterior.npz"),points=p,log_weights=w,free=free,
             labels=LABELS,log_evidence=logz,gas=gas,marks=marks,directions=names)
    ess = 1./np.sum(np.exp(w*2.),axis=0)
    info.update(labels=LABELS,log_evidence=logz.tolist(),ess=ess.tolist(),model=tag)
    info.update(pilot=pilot,proposal_shift=shift.tolist())
    print(info,flush=True)
    out.with_name("integrals.json").write_text(json.dumps(info,indent=2))
    out.write_text(json.dumps(dict(summary="Independent evidence integrals for separate reductions and resolutions. Check replication and prior normalization.",
        metrics={k:dict(value=z,unit="nat") for k,z in zip(LABELS,logz)})))


if __name__=="__main__":
    if len(sys.argv)==1:
        fixture()
    else:
        run(*sys.argv[1:])
