"""Keep the native column support identical to the surviving means."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from band_forecast import estimate, summarize, visit
from observations import Observation, means, total
from odds_table import compare, read
from passbands import arrays, layout, U


def run(*sources):
    dest = Path(os.environ["MCEG_RESULT"])
    g,y,_,_ = arrays()
    c = total(g,"correlated")
    ix = layout()[0]["G395H"]
    b,w = g["b"],g["wave"]
    assert g["guard"][328] and abs(w[328]-3.11459)<.00001
    masks = dict(original=np.ones(len(b),bool),point=b[:,328]==0,
        guards=b@g["guard"]==0,selected=b@((w>=3.184)&(w<=3.236))==0,
        strict=g["coverage"]>=.99)
    if sources[0]=="branch":
        sources = sources[1:]
        x = g["bwave"]
        q = (x>=3.28)&(x<=3.36)
        blue = (x>=3.05)&(x<3.28)
        peak = abs(x-3.31866)<.00001
        masks = dict(original=masks["original"],peak=~peak,partial=~q|masks["strict"],
                     Q=~q,blue=~blue,union=~(blue|q),both=~peak&masks["selected"])
    counts = {}
    groups = {"gas":{},"noCH4":{}}
    seeds = set()
    data = {}
    for src in sources:
        r = read(src,"reference")
        info = read(r["source"],"stats")
        assert info["done"] and info["usable"] and info["seed"] not in seeds
        seeds.add(info["seed"])
        groups[r["model"]][src] = {}
        with np.load(U/src/"draws.npz") as a:
            j = r["labels"].index("Edge-means")
            data[src] = a["y"],a["pi"][a["take"]],a["lw"][:,j]+r["log_z"][j]
    anchors = {}
    for key,keep in masks.items():
        use = np.any(b[keep]>0.,axis=0)
        assert not b[keep][:,~use].any()
        if key=="original":
            np.testing.assert_array_equal(use,g["use"])
        if key=="guards":
            assert not (use&g["guard"]).any()
        a = means(g,c,keep)
        z = Observation(y,c,w,mask=use)
        np.testing.assert_allclose(b[keep][:,use]@z.data,a.data,rtol=0.,atol=1.e-7)
        counts[key] = [len(a.data),len(z.data)]
        for src,(spectra,pi,mass) in data.items():
            r = read(src,"reference")
            ll = np.stack([visit(spectra,ix,v)[0] for v in (a,z)],axis=1)
            if key=="original":
                anchors[src] = ll[:,0]
            raw = (mass-anchors[src]+np.log(pi))[:,None]+ll
            m,cov = estimate(raw,pi)
            q = summarize(m)
            for tag,row in zip(("means","native"),np.c_[q.log_z,q.ess,q.peak,np.sqrt(cov.diagonal())]):
                if key=="original":
                    j = r["labels"].index("Edge-"+tag)
                    np.testing.assert_allclose(row,[r[s][j] for s in ("log_z","ess","peak","error")],
                                               rtol=0.,atol=1.e-6)
                groups[r["model"]][src][key+"-"+tag] = row.tolist()
            print(key,counts[key],src,q.ess.round(),flush=True)
    pairs = [(k+"-native",k+"-means") for k in masks]
    rows = list(compare(groups["gas"],groups["noCH4"],pairs))
    dest.with_name("masks.json").write_text(json.dumps(dict(
        counts=counts,results=rows,groups=groups),allow_nan=False,default=lambda x:x.item()))
    dest.write_text(json.dumps(dict(summary="Matched Edge changes on cuts of the same G395H data. Include all weight and agreement failures.")))


def contrast(groups,restore=None):
    from odds_table import supported
    from scipy.special import logsumexp

    keys = ("original",restore) if restore else ("original","Q","blue","union")
    names = [k+"-"+s for k in keys for s in ("native","means")]
    use,mass = {},{}
    for g,items in groups.items():
        keep = [k for k,d in items.items() if all(supported(d[j]) for j in names)]
        use[g] = keep
        mass[g] = np.array([[items[k][j][0] for j in names] for k in keep])
    if not all(use.values()):
        return dict(use=use)
    a,b = mass["gas"],mass["noCH4"]
    pair = (a[:,None]-b[None,:]).reshape(-1,len(names))
    pooled = logsumexp(a,axis=0)-logsumexp(b,axis=0)+np.log(len(b)/len(a))
    vals = np.vstack((pooled,pair))
    increments = (vals[:,::2]-vals[:,1::2]).T
    if restore:
        native,means = (vals[:,:2]-vals[:,2:]).T
        diff = native-means
        np.testing.assert_allclose(diff,increments[0]-increments[1],rtol=0.,atol=1.e-8)
        cases = (("means",means),("native",native),("difference",diff))
    else:
        full,q,blue,union = increments
        cases = (("with_blue",q-full),("without_blue",union-blue),
                 ("interaction",q-full-union+blue))
    effects = {}
    for key,z in cases:
        effects[key] = dict(pooled=z[0],low=z[1:].min(),high=z[1:].max(),
            stable=len(a)>=2 and len(b)>=2 and np.ptp(z[1:])<.5)
    return dict(use=use,effects=effects)


def collect(*jobs):
    dest = Path(os.environ["MCEG_RESULT"])
    old = read("uMatchedMasks","masks")
    groups = {"gas":{},"noCH4":{}}
    result = {}
    for i,job in enumerate(jobs):
        packed = read(job,"masks")
        counts = packed["counts"]
        assert list(counts.values())==[[528,3007],[527,3004],[524,2993],[505,2895],
                                      [460,2682],[437,2569],[510,2922]]
        for g,data in packed["groups"].items():
            assert not groups[g].keys()&data.keys()
            groups[g].update(data)
            if i==0:
                assert data.keys()==old["groups"][g].keys()
                for j,record in data.items():
                    for k,v in record.items():
                        if k.startswith("original"):
                            np.testing.assert_allclose(v,old["groups"][g][j][k],atol=1.e-6,rtol=0.)
        tests = [(k+"-native",k+"-means") for k in counts]
        rows = list(compare(groups["gas"],groups["noCH4"],tests))
        result[job] = dict(values=rows,interaction=contrast(groups),
            restore={k:contrast(groups,k) for k in counts if k!='original'})
    dest.with_name("interaction.json").write_text(json.dumps(
        result,allow_nan=False,default=lambda x:x.item()))
    dest.write_text(json.dumps(dict(summary="Test the role of Q and blue coverage in the sampling increment on matched ExoSpecDB measurements.")))


if __name__=="__main__":
    if sys.argv[1]=="compare":
        collect(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
