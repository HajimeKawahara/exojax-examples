"""Nautilus checkpoints for the shared atmosphere. Only final samples count."""
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.special import logsumexp

sys.path[:0] = [str(next(Path("work/gpu/sampler").glob("nautilus_sampler-1.0.6-*.whl"))),
                "work/unified/depot/methods/shared_evidence"]
from nautilus import Sampler
from integrals import split

from marginal import Atmosphere, free, LABELS, likelihood, prior, TEMPS, DELETED, EXTERNAL, COMMON, FIFTH, DEPTH
from passbands import U


def read(job):
    return json.loads((U/job/"stats.json").read_text())


def run(model,live,seed,goal,seconds,restart="-",balance="-",grid="Grid"):
    dest = Path(os.environ["MCEG_RESULT"])
    begin = time.monotonic()
    clock = lambda: round(time.monotonic()-begin,1)
    external = balance in ("uVisitQuad","uVisitFocus")
    common = balance in ("uCommonQuad","uCommonOdds","uCommonNodes")
    instrument = "co" if balance=="uCarbonQuad" else balance=="uInstrumentQuad"
    labels = DEPTH if instrument=="co" else FIFTH if instrument else EXTERNAL if external else COMMON if common else LABELS
    calibration = "uVisitQuad" if external else balance if instrument or balance=="uCommonNodes" else "uCommonQuad" if common else "uQuad"
    base = json.loads((U/calibration/"quadrature.json").read_text())
    assert base["labels"]==labels
    shifts = -np.array(base["references"]["gas" if external else model])
    if balance=="uVisitFocus":
        shifts[labels.index("Transfer-omitG395H")] -= 5.4
    if balance=="uCommonOdds":
        assert model=="gas"
        shifts[labels.index("Edge-sing")] += 4.
        shifts[labels.index("Edge-paired/SSS")] += 3.4
    extended = False
    if balance!="-" and not (external or common or instrument):
        guide = read(balance)
        assert guide["labels"]==LABELS
        extended = "targets" in guide
        if extended:
            assert guide["extra"]==DELETED
            shifts = np.asarray(guide["targets"][model])
        elif guide["model"]==model:
            assert guide["usable"]
            shifts = np.round(-np.array(guide["log_z"]),1)
        else:
            assert guide["usable"] and guide["model"]=="gas" and model!="gas"
            volume = np.array(base["references"]["gas"])-guide["log_z"]
            shifts += np.round(.7*(volume-volume[0]),1)
            shifts[:3] += 1.
    config = dict(model=model,live=int(live),seed=int(seed),labels=labels,shifts=shifts.tolist())
    if extended:
        config["extra"] = DELETED
    assert grid in ("Grid","Guide")
    if grid=="Guide":
        config["grid"] = grid
        if not external:
            bias = np.load(U/"uGuideCheck/bias.npy")
    checkpoint = dest.with_name("sampler.h5")
    assert not checkpoint.exists()
    if restart!="-":
        if (U/restart/"stats.json").exists():
            old = read(restart)
        else:
            # Recover the last complete Nautilus batch from an interrupted run.
            import h5py
            from trial import STORE
            ident = (U/restart/"ticket").read_text().split(".")[0]
            trial = STORE/"trials"/ident
            start,end = [json.loads((trial/(k+".json")).read_text()) for k in ("start","finish")]
            assert end["execution"]=="interrupted" and end["input_check"]=="matched"
            args = start["command"].split("unified/evidence_runs.py ")[1].split()
            assert args[:3]==[model,live,seed] and args[6:]==[balance,grid]
            with h5py.File(U/restart/"sampler.h5") as file:
                saved = file["sampler"].attrs
                assert saved["n_live"]==int(live) and saved["n_dim"]==len(free(model))
                old = dict(**config,calls=int(saved["n_like"]))
                assert old["calls"]>0 and old["calls"]%100==0
            print("Recover",ident,old["calls"],flush=True)
        assert old.get("grid","Grid")==grid
        assert all(old[k]==v for k,v in config.items())
        shutil.copyfile(U/restart/"sampler.h5",checkpoint)
    atm = Atmosphere(grid,model=model)
    terms = likelihood(96,svd=grid=="Guide",windows=extended,external=external,common=common,instrument=instrument)
    for temp in TEMPS:
        atm.load(temp)
        print("Loaded",temp,clock(),flush=True)

    def target(u):
        p = prior(u,model)
        y = atm(p)
        if grid=="Guide" and not external:
            y = y+bias[TEMPS.index(p[1])]
        ll = np.asarray(terms(y))
        assert np.isfinite(ll).all()
        return float(logsumexp(ll+shifts)),*ll

    sampler = Sampler(lambda u:u,target,n_dim=len(free(model)),n_live=int(live),
                      n_batch=100,seed=int(seed),filepath=checkpoint,resume=restart!="-")
    if restart!="-":
        assert sampler.n_like==old["calls"] and sum(map(len,sampler.points))>0
        # During exploration the revision can have temporarily unassigned
        # points and immediately after exploration there can be empty shells.
        for i in np.linspace(0,len(sampler.points)-1,min(len(sampler.points),15),dtype=int):
            if len(sampler.points[i]):
                k = len(sampler.points[i])//2
                ref = np.r_[sampler.log_l[i][k],list(sampler.blobs[i][k])]
                np.testing.assert_allclose(target(sampler.points[i][k]),ref,rtol=1.e-12,atol=1.e-8)
        print("Resume checked",sampler.n_like,clock(),flush=True)
    while True:
        done = sampler.run(f_live=.005,n_eff=int(goal),discard_exploration=True,
                 timeout=max(1.,min(45.,float(seconds)-clock())))
        print(int(sampler.n_like),len(sampler.bounds),round(float(sampler.f_live or 0.),5),
              round(float(sampler.n_eff),1),clock(),flush=True)
        if done or clock()>=float(seconds)-1.:
            break
    usable = bool(sampler.explored and sampler.discard_exploration and min(sampler.shell_n)>0)
    summary = dict(**config,calls=int(sampler.n_like),goal=int(goal),seconds=clock(),
                   done=bool(done),usable=usable,explored=bool(sampler.explored),
                   n_eff=float(sampler.n_eff),n_shells=len(sampler.bounds))
    data = {}
    if usable:
        u,w,q,blobs = sampler.posterior(return_blobs=True)
        ll = np.column_stack([blobs[n] for n in blobs.dtype.names])
        np.testing.assert_allclose(q,logsumexp(ll+shifts,axis=1),rtol=0.,atol=1.e-8)
        est = split(ll,shifts,w,sampler.log_z)
        share = np.exp(est.log_z+shifts-sampler.log_z)
        np.testing.assert_allclose(share.sum(),1.,atol=1.e-10)
        summary.update(log_z=est.log_z.tolist(),ess=est.ess.tolist(),
                       peak=est.peak.tolist(),share=share.tolist(),draws=len(u))
        if done:
            data.update(u=u,p=np.array([prior(x,model) for x in u]),ll=ll,lw=est.log_weights)
        else:
            # The entire population is already stored in sampler.h5.
            peak = np.unique(est.log_weights.argmax(0))
            data.update(checkpoint_rows=peak,checkpoint_u=u[peak],checkpoint_ll=ll[peak])
        if extended:
            n = len(LABELS)
            for key in ("log_z","ess","peak","share"):
                summary["extra_"+key] = summary[key][n:]
                summary[key] = summary[key][:n]
            if done:
                for key in ("ll","lw"):
                    data["extra_"+key] = data[key][:,n:]
                    data[key] = data[key][:,:n]
        print("ESS",np.round(est.ess).astype(int),flush=True)
    assert not done or usable
    np.savez(dest.with_name("posterior.npz"),**data)
    dest.with_name("stats.json").write_text(json.dumps(summary))
    dest.write_text(json.dumps(dict(summary=model+" "+str(seed)+" after "+str(sampler.n_like)
        +" calls. "+("Proposal target met. Check each column." if done else "Checkpoint only."))))


if __name__=="__main__":
    run(*sys.argv[1:])
