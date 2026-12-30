"""Secondary reweighting of the opened transit. Report support for every comparison."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from methods.shared_evidence.integrals import summarize

from likelihood import training
from measure import CASES, bins
from noise import Noise, joint
from posterior import draws, MODELS
from run import WORK
from score import table


def opened():
    event = json.loads((WORK/"first-access.json").read_text())
    root = WORK/event["output"]
    if event!=json.loads((root/"event.json").read_text()):
        raise ValueError("Mismatched scoring event.")
    t = training()
    t["yG"] = np.load(root/"native.npy")
    np.testing.assert_allclose(t["B"]@t["yG"],t["yB"],atol=1.e-9,rtol=0.)
    return root,t


class Variants:
    def __init__(self,t,extra=None):
        self.obs = [t["y"+b] for b in "GSM"]
        self.cuts = np.cumsum([len(x) for x in self.obs])[:-1]
        self.noise = {b:Noise(t,b) for b in "GSM"}
        self.noise["B"] = Noise(t,"G",t["B"])
        self.settings = {"base":"BGSM","stellar":"BGSM"}
        for label,r,phase in (("R100",100,0.),("R600",600,0.),("half",300,.5),("ten",0,0.)):
            _,a = bins(t["wG"],t["eG"],t["det"],r,phase)
            self.noise[label] = Noise(t,"G",a)
            self.settings[label] = (label,"G","S","M")
        for label,kw in [("AR-10",dict(rho=-.10)),("AR15",dict(rho=.15)),("AR25",dict(rho=.25)),
                         ("offset100",dict(offset=100.)),("offset400",dict(offset=400.)),
                         ("G115",dict(scale=1.15))]:
            keys = []
            for b in "BGSM":
                if b in "SM" and "offset" not in kw:
                    keys.append(b)
                    continue
                self.noise[label+b] = (Noise(t,"G",t["B"],**kw) if b=="B" else Noise(t,b,**kw))
                keys.append(label+b)
            self.settings[label] = keys
        self.noise["S120"] = Noise(t,"S",scale=1.2)
        self.noise["M10"] = Noise(t,"M",limit=10.)
        self.settings["S120"] = ("B","G","S120","M")
        self.settings["M10"] = ("B","G","S","M10")
        if extra:
            self.noise.update(extra)
            self.settings.update({k:(k,"G","S","M") for k in extra})

    def __call__(self,pred):
        z = [x-y for x,y in zip(np.split(pred,self.cuts,axis=1),self.obs)]
        cache = {}
        def terms(key,idx):
            if key not in cache:
                cache[key] = self.noise[key](z[idx])
            return cache[key]
        out = []
        for name,(b,g,s,m) in self.settings.items():
            aux = [terms(s,1),terms(m,2)]
            out.append(np.column_stack([joint([terms(k,0),*aux],shared=name=="stellar") for k in (b,g)]))
        return np.stack(out,axis=1)


def diagnostics(ll,base,run):
    def reduce(weights):
        return summarize(weights.reshape(len(weights),-1))
    mass = ll+np.tile(base,(1,2))[:,None,:]
    est = reduce(mass)
    shape = mass.shape[1:]
    return dict(z=est.log_z.reshape(shape),ess=est.ess.reshape(shape),peak=est.peak.reshape(shape),
                rep=np.stack([reduce(mass[run==k]).log_z.reshape(shape) for k in np.unique(run)]))


def compare(out, names, results, filename="sensitivity.csv"):
    rows = []
    for gas in list(results)[1:]:
        a,b = results["all"],results[gas]
        odds = a["z"]-b["z"]
        updates = odds[:,3:]-odds[:,:3]
        reps = a["rep"]-b["rep"]
        span = np.ptp(reps[:,:,3:]-reps[:,:,:3],axis=0)
        for k,name in enumerate(names):
            for j,case in enumerate(CASES):
                ix = [j,3+j]
                ess = min(x["ess"][k,ix].min() for x in (a,b))
                peak = max(x["peak"][k,ix].max() for x in (a,b))
                delta = updates[k,j]
                reliable = ess>=200 and peak<=.05 and span[k,j]<=max(.5,.1*abs(delta))
                rows.append([name,gas,case,*odds[k,ix],delta,delta-updates[k,0],
                             ess,peak,span[k,j],reliable])
    table(out,filename,"variant gas case lnK_B lnK_N update interaction min_ess peak replicate_span stable",rows)


def check(jobs,models=MODELS):
    out = Path(os.environ["W39_JOB"])
    root,t = opened()
    scored = json.loads((root/"estimates.json").read_text())
    variants = Variants(t)
    results = {}
    for name in models:
        p,base,pred,ll,run = draws(jobs,name)
        v = np.concatenate([variants(pred[k:k+256]) for k in range(0,len(p),256)])
        np.testing.assert_allclose(v[:,0,:3],ll,atol=1.e-7,rtol=0.)
        # Smoothly downweight blue aerosol slopes under a truncated exponential prior.
        color = np.log(6./(1.-np.exp(-6.)))-p[:,3]
        cooler = np.where(p[:,1]<=1300.,np.log(750./700.),-np.inf)
        priors = np.column_stack((color,cooler))
        v = np.concatenate((v,v[:,0:1]+priors[:,:,None]),axis=1)
        results[name] = diagnostics(v,base,run)
        diff = results[name]["z"][0]-scored[name]["z"]
        np.testing.assert_allclose(diff[:3],0.,atol=1.e-7)
        np.testing.assert_allclose(diff[3:],diff[3],atol=1.e-7,rtol=0.)
        if name=="all":
            common = diff[3]
        np.testing.assert_allclose(diff[3],common,atol=1.e-7,rtol=0.)
        print(name,len(p),flush=True)
    compare(out,[*variants.settings,"cloud","T1300"],results)


if __name__=="__main__":
    check(sys.argv[1:])
