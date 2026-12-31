"""Paired quadrature checks on posterior draws, with matched temperature axes."""
import sys
import numpy as np
from scipy.special import logsumexp

from likelihood import ARMS
from replay import evaluate, terms, stats
from trial import WORK, OUT, read, save, digest


def sample(jobs, size, seed):
    rng = np.random.default_rng(seed)
    records, samples = [], []
    for job in jobs:
        root = WORK/job
        meta = read(root/"replay.json")
        if digest(root/"mass.npz") != meta["files"]["mass.npz"]:
            raise ValueError("Changed replay")
        with np.load(root/"mass.npz") as f:
            mass = f["base"][:,None]+f["logl"][:,:4]
            params, ll = f["p"], f["logl"][:,:4]
        for key,slot in meta["slots"].items():
            sl = slice(slot["start"],slot["end"])
            lw = mass[sl]-logsumexp(mass[sl],axis=0)
            mix = logsumexp(lw,axis=1)-np.log(4.)
            ix = np.searchsorted(np.exp(mix).cumsum(),(np.arange(size)+rng.random())/size)
            records.append(dict(key=key,model=slot["model"],z=slot["z"][:4]))
            samples.append((params[sl][ix],ll[sl][ix],lw[ix]-mix[ix,None]))
    return records, [np.concatenate(v) for v in zip(*samples)]


def main(main,omit,size):
    seed = 11041105
    records,(p,nominal,w) = sample([main,omit],size,seed)
    alt = {}
    for label,grid in (("sparse",4),("twice",2),("layers",3)):
        result=[]
        for b in "GS":
            job = f"opt{b}{grid}"
            batch = 4 if grid==4 else 2
            raw = evaluate(b,p,None,batch=batch,job=job,bins=2 if b=="G" or grid==4 else 1)
            result.append(terms(b,p,raw,job=job))
            del raw
        g,s = result
        alt[label] = np.column_stack((g,g+s))
    for i, rec in enumerate(records):
        sl = slice(i*size,(i+1)*size)
        for label,ll in alt.items():
            value = stats(w[sl]+ll[sl]-nominal[sl])
            z = np.array(rec["z"])+value["z"]-logsumexp(w[sl],axis=0)
            rec[label] = dict(z=z.tolist(),ess=value["ess"],peak=value["peak"])
        print(rec["key"],np.round(np.array(rec["sparse"]["z"])-rec["z"],4))
    summary={}
    def arm(model,key):
        entries=[v for v in records if v["model"]==model]
        z = np.array([v["z"] if key=="nominal" else v[key]["z"] for v in entries])
        return logsumexp(z,axis=0)-np.log(len(z)), z
    for model in sorted({v["model"] for v in records}-{"all"}):
        results={}
        for key in ("nominal",*alt):
            full,a=arm("all",key)
            omit,b=arm(model,key)
            logbf=full-omit
            delta=(a-b)[:,1::2]-(a-b)[:,::2]
            row=dict(logbf=logbf.tolist(), change=(logbf[1::2]-logbf[::2]).tolist(),
                     spread=np.ptp(delta,axis=0).tolist())
            if key!="nominal":
                checks=[v[key] for v in records if v["model"] in ("all",model)]
                row.update(min_ess=min(min(v["ess"]) for v in checks),
                           peak=max(max(v["peak"]) for v in checks))
            results[key]=row
        summary[model]=results
        print(model, {k:np.round(a["change"],3) for k,a in results.items()})
    save(OUT/"effect.json",dict(seed=seed, samples_per_run=size, arms=ARMS[:4],
         note="Only sparse, twice and layers share the six off-node temperatures. Diagnostic only.",
         slots=records,gas=summary))


if __name__ == "__main__":
    main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
