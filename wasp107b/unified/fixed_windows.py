"""Locate changes in native conditional cost for fixed fit predictions."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from detail import conditional, Conditional, layout, U


WINDOWS = [(2.92,3.08),(3.05,3.28),(3.28,3.36),(3.36,3.55),(4.15,4.50),(4.50,5.)]


def gas_costs(obs,op,z,calibration=False):
    from orthogonal import clean

    names,w,c,*_ = clean(obs,op)
    r = w@z
    inv = np.linalg.inv(c[:8,:8])
    last = inv/np.sqrt(np.diag(inv))[:,None]
    np.testing.assert_allclose(last[[2,3,7]]@w[:8],w[8:11],atol=1.e-8)
    np.testing.assert_allclose(np.diag(last@c[:8,:8]@last.T),1.,atol=1.e-9)
    h = last@r[:8]
    joint = (r[:8]*(inv@r[:8])).sum(0)
    for i in range(8):
        keep = np.delete(np.arange(8),i)
        q = np.linalg.solve(c[np.ix_(keep,keep)],r[keep])
        np.testing.assert_allclose(joint-(q*r[keep]).sum(0),h[i]**2,atol=1.e-8)
    result = dict(joint=joint.tolist(),last=dict(zip(names[:8],h.tolist())),z=r[:8].tolist())
    if calibration:
        q = (r[11:]*np.linalg.solve(c[11:,11:],r[11:])).sum(0)
        assert np.all(q+joint<=np.sum((op.T@z)**2,axis=0)+1.e-8)
        result.update(calibration=q.tolist(),gases=names[:8])
    return result


def run(*jobs,major=False,carbon=False,pairs=False):
    obs,op = conditional()
    ix = layout()[0]["G395H"][obs.mask]
    fits = {}
    if pairs:
        grid,*labels = jobs
        def spectrum(key):
            job,label = key.split("/")
            if grid!="-":
                with np.load(U/grid/"forecasts.npz") as f:
                    return f[key][ix]
            with np.load(U/job/"fits.npz") as f:
                return f[label+"_y"][ix]
        for pair in labels:
            a,b = pair.split(",")
            fits[pair] = spectrum(a)-spectrum(b)
        z = np.column_stack(list(fits.values()))
    else:
        for job in jobs:
            with np.load(U/job/"fits.npz") as f:
                for name in f.files:
                    if name.endswith("_y"):
                        fits[job+"/"+name[:-2]] = f[name][ix]
        z = obs.data[:,None]-np.column_stack(list(fits.values()))
    def cost(x):
        return (x*x).sum(0)
    q = cost(op.bin_operator@z)
    extra = cost(op.T@z)
    np.testing.assert_allclose(q+extra,cost(obs.white(z)),atol=1.e-6,rtol=0.)
    data = dict(names=list(fits),means=q.tolist(),extra=extra.tolist(),windows={})
    if major:
        data.update(gas_costs(obs,op,z,pairs))
    elif "uNHExtra" in jobs:
        tests = json.loads((U/"uAmmoniaComparison/tests.json").read_text())
        for tag,pair in tests.items():
            job,view = tag.split("/")
            w = pair["refit"]["views"]
            with np.load(U/job/"fits.npz") as f:
                key = "noise"+view+"frontCS@30"
                i,j = [data["names"].index(job+"/"+str(f[key+s+"_best"])) for s in ("@1245","")]
            old = [w[k]["G395H"]["delta_q"] for k in ("Three-means","Three")]
            np.testing.assert_allclose([q[i]-q[j],extra[i]-extra[j]], [old[0],old[1]-old[0]],
                                       rtol=0.,atol=1.e-6)
    regions = ([(0.,3.77),(2.8,3.05),(3.9,4.1)]+WINDOWS[1:] if major else WINDOWS)
    if carbon:
        regions = WINDOWS[-2:]+[(4.52,4.82),(4.82,5.),(4.87,4.95)]
    for lo,hi in regions:
        mask = (obs.wave>=lo)&(obs.wave<=hi)
        row = {}
        for key,m in (("first",mask),("last",~mask)):
            a = Conditional(obs.cov,op.bins,m)
            b = Conditional(obs.cov,op.bins,m,rtol=1.e-10)
            assert a.rank==b.rank
            part = cost(a.T@z)
            np.testing.assert_allclose(part,cost(b.T@z),atol=1.e-6,rtol=0.)
            assert np.all(part<=extra+1.e-6)
            rank,v = (a.rank,part) if key=="first" else (op.rank-a.rank,extra-part)
            row[key] = dict(rank=int(rank),q=v.tolist())
        data["windows"][f"{lo}-{hi}"] = row
        print(lo,hi,row["first"]["rank"],row["last"]["rank"],flush=True)
    out = Path(os.environ["MCEG_RESULT"])
    out.with_name("windows.json").write_text(json.dumps(data,allow_nan=False))
    message = ("Squared separation of two predictions within bins. Include fixed line and calibration projections." if pairs else
               "Native conditional costs at fixed fitted spectra. Window first or last given the same 528 means.")
    out.write_text(json.dumps(dict(summary=message)))


if __name__=="__main__":
    if sys.argv[1]=="pairs":
        run(*sys.argv[2:],major=True,pairs=True)
    elif sys.argv[1] in ("major","carbon"):
        run(*sys.argv[2:],major=True,carbon=sys.argv[1]=="carbon")
    else:
        run(*sys.argv[1:])
