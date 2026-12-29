"""Diagnose large guide weights with independent Nautilus shell coverage."""
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

from passbands import U

sys.path[:0] = [str(next(Path("work/gpu/sampler").glob("nautilus_sampler-1.0.6-*.whl"))),
                str(U/"depot/methods/shared_evidence")]
from nautilus import Sampler
from nautilus_runs import Run, pool
from integrals import split


def stored_only(x):
    raise AssertionError("Use the archived likelihood. No new draws.")


def restore(job,info,folder):
    root = U/job
    path = Path(folder)/(job+".h5")
    shutil.copyfile(root/"sampler.h5",path)
    with np.load(root/"posterior.npz") as data:
        partial = "checkpoint_rows" in data
        keep = data["checkpoint_rows"] if partial else slice(None)
        u = data["checkpoint_u" if partial else "u"]
        z = info["log_z"]+info.get("extra_log_z",[])
        ll = data["checkpoint_ll" if partial else "ll"]
        if "extra" in info and not partial:
            ll = np.column_stack((ll,data["extra_ll"]))
    sampler = Sampler(lambda x:x,stored_only,n_dim=u.shape[1],n_live=info["live"],
                      seed=info["seed"],filepath=path,n_batch=100,resume=True)
    assert sampler.n_like==info["calls"] and sampler.explored and sampler.discard_exploration
    x,w,lp,blobs = sampler.posterior(return_blobs=True)
    full = np.column_stack([blobs[k] for k in blobs.dtype.names])
    np.testing.assert_array_equal(x[keep],u)
    np.testing.assert_array_equal(full[keep],ll)
    shifts = np.array(info["shifts"])
    est = split(full,shifts,w,sampler.log_z)
    if partial:
        assert not info["done"] and len(x)==info["draws"]
        np.testing.assert_array_equal(keep,np.unique(est.log_weights.argmax(0)))
    np.testing.assert_allclose(est.log_z,z,rtol=0.,atol=1.e-9)
    return Run(stored_only,sampler,shifts,x,np.empty((len(x),0)),est)


def compare(*jobs):
    out = Path(os.environ["MCEG_RESULT"])
    meta = [json.loads((U/job/"stats.json").read_text()) for job in jobs]
    assert len(set(m["seed"] for m in meta))==len(jobs)
    for m in meta:
        assert m["usable"] and m["grid"]=="Guide"
        for k in ("model","labels","extra"):
            assert m.get(k)==meta[0].get(k)
    result = {}
    with tempfile.TemporaryDirectory() as folder:
        runs = [restore(j,m,folder) for j,m in zip(jobs,meta)]
        test = pool(*runs)
        for i,(job,run) in enumerate(zip(jobs,runs)):
            peak = run.estimate.log_weights.argmax(0)
            rows = run.points[peak]
            densities = []
            for r in runs:
                s = r.sampler
                index = s.shell_association(rows)
                assert min(index)>=0
                densities.append((np.log(s.shell_n)-s.shell_log_v)[index])
            ratio = np.stack(densities)-densities[i]
            result[job] = dict(indices=peak.tolist(),log_density_difference=ratio.tolist(),
                               delta_log_z=test.delta_log_z[i].tolist(),share=test.share[i].tolist())
            print(job,np.round(test.delta_log_z[i],2),flush=True)
    data = dict(jobs=jobs,labels=m["labels"]+m.get("extra",[]),results=result,
                diagnostic_ess=test.estimate.ess.tolist(),diagnostic_peak=test.estimate.peak.tolist())
    out.with_name("shells.json").write_text(json.dumps(data))
    out.write_text(json.dumps(dict(summary="Coverage and weight diagnostic using independent guide shells. No evidence estimate for physical inference.")))


if __name__=="__main__":
    if sys.argv[1]=="audit":
        with tempfile.TemporaryDirectory() as folder:
            counts = {}
            for job in sys.argv[2:]:
                meta = json.loads((U/job/"stats.json").read_text())
                counts[job] = len(restore(job,meta,folder).points)
            Path(os.environ["MCEG_RESULT"]).with_name("audit.json").write_text(json.dumps(dict(counts=counts,
                summary="Restored checkpoint populations, peak rows and log integrals. Numerical check only.")))
    else:
        compare(*sys.argv[1:])
