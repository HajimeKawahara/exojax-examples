"""What does F322W2 contribute to the conditional methane discrepancy?"""
import json
import os
from pathlib import Path
import sys

import numpy as np

from band_forecast import estimate, selected, summarize, visit, U
from observations import Observation
from passbands import Sample
from errors import law as external

WINDOWS = dict(dip=(3.17,3.23),core=(3.28,3.36),lines=(3.13,3.4426),
               blue=(3.05,3.28),edge=(2.45,2.57),all=(0.,5.))


def cuts(y,obs):
    v,ix = obs.obs["F322W2"],obs.ix["F322W2"]
    assert v.mask.all() and len(ix)==100
    full = visit(y,ix,v)[0]
    for key,(lo,hi) in WINDOWS.items():
        r = (v.wave>=lo)&(v.wave<=hi)
        order = np.argsort(r,kind="stable")
        test = Observation(v.data[order],v.cov[np.ix_(order,order)],v.wave[order])
        cut = r[order]
        train,cdf = visit(y,ix[order],test,cut)
        if r.all():
            np.testing.assert_allclose(train,0.,atol=1.e-8)
        else:
            direct = Observation(v.data,v.cov,v.wave,mask=~r)
            np.testing.assert_allclose(visit(y,ix,direct)[0],train,rtol=0.,atol=1.e-7)
        np.testing.assert_allclose(visit(y[:7],ix[order],test)[0],full[:7],rtol=0.,atol=1.e-7)
        norm = -np.log(test.L.diagonal()[cut]).sum()-.5*cut.sum()*np.log(2.*np.pi)
        yield key,train-full,cdf,norm,int(r.sum())


def run(source,inputs,code):
    dest = Path(os.environ["MCEG_RESULT"])
    def get(job,key):
        return json.loads((U/job/(key+".json")).read_text())
    meta = get(source,"reference")
    a = dict(np.load(U/source/"draws.npz"))
    b = dict(np.load(U/inputs/"draws.npz"))
    clean = source[:-3]+"Clean"
    post = np.load(U/clean/"weights.npz")
    old = get(clean,"contrast")["tests"]
    ref = get(source[:-3]+"Views","views")["results"]
    check = get("uNoise"+code,"estimates")["entries"][source]["results"]
    for v in (b,post):
        np.testing.assert_array_equal(v["take"],a["take"])
    pi = a["pi"][a["take"]]
    mass = a["lw"]+meta["log_z"]
    views = ["native","means","sing","CH4","CH4Only","lines"]
    extra = [post["add_"+k]+meta["log_z"][1]+old[k]["add"]["log_change"] for k in views[3:]]
    bases = np.column_stack([mass[:,:3],*extra])
    data,full_data = {},{}
    for law,change in dict(Edge=0.,Mix=b["shift"],Transfer=mass[:,3]-mass[:,0]).items():
        raw = bases+np.broadcast_to(change,len(pi))[:,None]
        q = summarize(raw)
        stops = [ref[law][k]["z"] for k in views[:2]]
        stops += [check["Mix-sing"]["log_z"] if law=="Mix" else meta["log_z"][2 if law=="Edge" else 5]]
        stops += [ref[law]["Clean/add_"+k]["z"] for k in views[3:]]
        np.testing.assert_allclose(q.log_z,stops,atol=1.e-6,rtol=0.)
        main = selected(law)
        band = "F322W2"
        full = visit(a["y"],main.ix[band],main.obs[band])[0]
        for variant in ("","Pegasus","tshirt"):
            name = law+("-"+variant if variant else "")
            obs = Sample(level="none",camera=variant,subset=[band],
                covariance=lambda k,w,s:external(k,w,s,law))
            change_band = visit(a["y"],obs.ix[band],obs.obs[band])[0]-full
            if not variant:
                np.testing.assert_allclose(change_band,0.,atol=1.e-8)
            new = raw+change_band[:,None]
            q = summarize(new)
            _,cov = estimate(new+np.log(pi[:,None]),pi)
            full_data[name] = dict(log_z=q.log_z.tolist(),ess=q.ess.tolist(),
                peak=q.peak.tolist(),sd=np.sqrt(np.diag(cov)).tolist())
            result = {}
            for key,delta,cdf,norm,n in cuts(a["y"],obs):
                z = new+delta[:,None]
                if key=="all":
                    np.testing.assert_allclose(z,raw-full[:,None],rtol=0.,atol=1.e-7)
                train = summarize(z)
                _,cov = estimate(z+np.log(pi[:,None]),pi)
                w = np.exp(train.log_weights)
                gain = q.log_z-train.log_z+norm
                result[key] = dict(n=n,logp=gain.tolist(),log_train=train.log_z.tolist(),
                    ess=train.ess.tolist(),peak=train.peak.tolist(),sd=np.sqrt(np.diag(cov)).tolist(),
                    tail=(w.T@cdf).tolist(),above=(w.T@(a["p"][:,6]>=-6.)).tolist())
            print(name,result["dip"]["tail"][:3],flush=True)
            data[name] = result
    dest.with_name("camera.json").write_text(json.dumps(dict(source=source,views=views,results=data,full=full_data)))
    dest.write_text(json.dumps(dict(summary="Leave out a camera window under each stated G395H sampling. Keep all other observations. Check support before comparison.")))


def composition(source,inputs):
    from camera_terms import SCALES
    from marginal import TEMPS
    dest = Path(os.environ["MCEG_RESULT"])
    stem = source[:-3]
    def read(job,key):
        return json.loads((U/job/(key+".json")).read_text())
    ref = read(source,"reference")
    assert ref["model"]=="gas"
    old = read(stem+"CleanAtoms","elements")["1.0"]["Mix-"+source]
    check = read(stem+"CameraScales","calibration")["data"]["primary"]["records"]
    a = dict(np.load(U/source/"draws.npz"))
    b = np.load(U/inputs/"draws.npz")
    post = np.load(U/(stem+"Clean")/"weights.npz")
    for data in (b,post):
        np.testing.assert_array_equal(data["take"],a["take"])
    names = ["add_"+s for s in ("H2O","CO","COOnly","CH4","CH4Only","lines")]+["remove_lines"]
    ids = [0,1,2,9]
    views = ["native","means","sing","full",*names]
    base = np.column_stack([a["lw"][:,ids],*[post[k] for k in names]])
    pi = a["pi"][a["take"]]
    p = a["p"]
    key = "F322W2"
    def camera(law):
        obs = selected(law)
        v = obs.obs[key]
        return visit(a["y"],obs.ix[key],v)[0],v.logdet/2
    initial = camera("Edge")[0]
    results = {}
    for law,(l,s) in dict(Edge=(.5,0),Mix=(1,0),**SCALES).items():
        ll,c = camera(law)
        q = base+(ll-initial)[:,None]
        result = summarize(q)
        _,cov = estimate(q+np.log(pi)[:,None],pi)
        sd = np.sqrt(cov.diagonal())
        control = check[f"{l:g}/{s:g}"]
        z = result.log_z[:4]+np.array(ref["log_z"])[ids]-c
        for k,val in zip(("log_z","ess","peak","sd"),(z,result.ess,result.peak,sd)):
            np.testing.assert_allclose(val[:4],control[k][1],rtol=1.e-9,atol=1.e-7)
        logw = result.log_weights
        w = np.exp(logw)
        def quant(x,u):
            return np.quantile(x,[.16,.5,.84],weights=u,method="inverted_cdf").tolist()
        rows = {}
        for i,(label,u) in enumerate(zip(views,w.T)):
            r = dict(ratio=u@b["ratio"],interval=quant(b["ratio"],u),above=u@(p[:,6]>=-6.),
                log_ch4=quant(p[:,6],u),temperature=(u@(p[:,1:2]==TEMPS)).tolist(),
                kl=w[:,0]@(logw[:,0]-logw[:,i]),ess=result.ess[i],peak=result.peak[i],sd=sd[i])
            if law=="Mix" and label in old:
                for k,v in old[label].items():
                    np.testing.assert_allclose(r[k],v,rtol=1.e-8,atol=1.e-7)
            rows[label] = r
        results[law] = rows
    dest.with_name("composition.json").write_text(json.dumps(dict(source=source,
        temperatures=TEMPS,results=results)))
    dest.write_text(json.dumps(dict(summary="One-bar atmospheric C/O and methane shifts on matched samplings and alternative noise laws. Each run needs independent replication.")))


if __name__=="__main__":
    if sys.argv[1]=="composition":
        composition(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
