"""Separate methane and water within the same conditional two-dimensional space."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from band_forecast import estimate, summarize
from detail import conditional
from native import stellar
from odds_table import compare, read, U
from orthogonal import clean, line_pairs
from pair_noise import shifted


def run(order,nominal,focused,*sources):
    dest = Path(os.environ["MCEG_RESULT"])
    lookup = read(nominal,"detail")
    with (U/"uTableAll/integrals.csv").open() as f:
        before = {(r["source"],r["view"]):float(r["log_z"]) for r in csv.DictReader(f)}
    if focused!="-":
        lookup.update(read(focused,"detail"))
    obs,op = conditional()
    names,V,c,*_ = clean(obs,op)
    keys,W = line_pairs(obs,names,V,c)
    which = ["H2OOnly","CH4Only","H2O-CH4","H2O+CH4"]
    W = W[[keys.index(k) for k in which]]
    cor = W@obs.cov@W.T
    np.testing.assert_allclose(cor[2:,2:],np.eye(2),atol=1.e-8)
    precision = np.linalg.inv(cor[:2,:2])
    groups,control = {},{}
    for item in sources:
        src,atoms,_ = item.split(",")
        old = lookup[src]
        y,lw,pi = shifted(src,atoms)
        labels = ["Edge"] if atoms=="focused" else ["Mix","Transfer","Edge"]
        lp,pred = stellar(y,obs,op,W,int(order))
        dz = W@obs.data-pred
        plane = -.5*(dz[:,:,2:]**2).sum(2)
        np.testing.assert_allclose(plane,-.5*((dz[:,:,:2]@precision)*dz[:,:,:2]).sum(2),
                                   rtol=1.e-8,atol=1.e-7)
        primary = logsumexp(lp[:,:,1],axis=1)
        terms = {}
        both = ("means","outside")
        for name,part in zip(["none",*which,"both"],[0.,*(-.5*dz**2).transpose(2,0,1),plane]):
            for tag,weights in zip(both,[lp[:,:,1]+part,lp[:,:,0]-plane+part]):
                terms[tag+"+"+name] = logsumexp(weights,axis=1)-primary
        terms["drop"] = logsumexp(lp[:,:,0]+.5*dz[:,:,1]**2,axis=1)-primary
        change = np.stack(list(terms.values()),axis=1)
        for j,label in enumerate(labels):
            a = np.array(old["values"][label]["integrals"])
            x = lw[:,[j]]+a[0,0]+change
            masses,cov = estimate(x+np.log(pi[:,None]),pi)
            t = summarize(masses)
            points = np.stack([t.log_z,t.ess,t.peak,np.sqrt(np.diag(cov))],axis=1)
            sol = dict(zip(terms,points.tolist()))
            reference = [sol[k] for k in ("means+none","means+H2O-CH4",
                                           "outside+H2O+CH4","outside+both")]
            np.testing.assert_allclose(reference,a,atol=1.e-6,rtol=1.e-7)
            if atoms!="focused":
                for key,sign,name in (("means+CH4Only",-1,"add"),("drop",1,"remove")):
                    actual = sol[key][0]+sign*.5*np.log(2*np.pi)
                    stored = before[src,label+"-Clean/"+name+"_CH4Only"]
                    np.testing.assert_allclose(actual,stored,atol=1.e-6,rtol=0.)
            model = old["model"]
            groups.setdefault(label,dict(gas={},noCH4={}))[model][src] = sol
        print(src,labels,flush=True)
    for law,banks in groups.items():
        paths = []
        for start in both:
            root = start+"+"
            paths.append((root+"both",root+"none"))
            for name in which:
                paths += [(root+name,root+"none"),(root+"both",root+name)]
        control[law] = list(compare(banks["gas"],banks["noCH4"],paths))
    dest.with_name("plane.json").write_text(json.dumps(dict(
        corr=cor.tolist(),samples=groups,tests=control),default=lambda v:v.item(),allow_nan=False))
    dest.write_text(json.dumps(dict(summary="Two equivalent bases for the water and methane plane. Scalar effects overlap. Scores conditional on the same means.")))


if __name__=="__main__":
    run(*sys.argv[1:])
