"""Check dispersion in the other MIRI products and in covariance refits."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import block_diag
from scipy.stats import multivariate_normal

from errors import law
from miri_scatter import read, scan, selected, profile, joint_check, TAGS, U
from passbands import Sample

LAWS = ("MIRIFloor","MIRITail","MIRIBand","MIRIFlat")


def check_covariance():
    main = selected("Three-full")
    for rule in LAWS:
        obs = selected(rule+"-full")
        for key,v in main.obs.items():
            cov = obs.obs[key].cov
            if key!="MIRI":
                np.testing.assert_array_equal(cov,v.cov)
                continue
            w = v.wave
            nominal = Sample(cut="full",subset=[key]).obs[key].cov
            if rule=="MIRIFlat":
                np.testing.assert_allclose(v.cov-cov,nominal-6400.*np.eye(len(w)),atol=1.e-7)
            else:
                keep = {"MIRIFloor":False,"MIRITail":w>10.5,"MIRIBand":(w<8.)|(w>10.)}[rule]
                np.testing.assert_allclose(v.cov-cov,nominal*(1.-np.asarray(keep)),atol=1.e-7)


def reductions(n):
    check_covariance()
    archive = read("uMiriScatterQR","scatter")
    labels = [j+"/noiseThree-full"+t for j,tags in TAGS.items() for t in tags]
    spectra = []
    for row in labels:
        j,k = row.split("/")
        with np.load(U/j/"fits.npz") as f:
            spectra.append(f[k+"_510_y"])
    report = {}
    for name in ("full","short","Eureka","CASCADe","TEATRO"):
        for rule,tag in (("Three","Three"),("MIRIFloor","Floor")):
            obs = Sample(cut="science" if name=="short" else "full",subset=["MIRI"],
                    miri="" if name in ("short","full") else name,level="none",
                    covariance=lambda k,w,s:law(k,w,s,rule))
            y = np.stack([obs.data-obs.observe(s) for s in spectra],axis=1)
            v = obs.obs["MIRI"]
            m = len(obs.data)
            use = (obs.wave<8.)|(obs.wave>10.)
            results = scan(v.L,np.zeros((m,0)),np.arange(m),y,obs.wave,n)
            for j,r,a in zip(labels,results,y.T,strict=True):
                if name=="full":
                    old = archive[tag+"/"+j]
                    for k in ("q","lower","placed","minimum","joint"):
                        np.testing.assert_allclose(r[k],old[k],atol=1.e-7)
                total = multivariate_normal.logpdf(a,cov=v.cov)
                rest = multivariate_normal.logpdf(a[use],cov=v.cov[use][:,use])
                if name=="full":
                    np.testing.assert_allclose(total,old["whole"],atol=1.e-7)
                report[name+"/"+tag+"/"+j] = dict(r,n=m,whole=total,rest=rest,band=total-rest)
            print(name,m,tag,len(report),flush=True)
    return report


def refits(j,n,items):
    check_covariance()
    report = {}
    if items:
        entries = [s.split("/") for s in items]
        assert j=="selected"
    else:
        entries = [(j,k) for k in sorted({k[:-4] for k in read(j,"scores")})]
    seen = set()
    for rule in (*LAWS,"Three"):
        labels = [(src,k) for src,k in entries if k.startswith("noise"+rule+"-full")]
        if not labels:
            continue
        assert items or len(labels)==6
        obs = selected(rule+"-full")
        rows = obs.rows["MIRI"]
        chol = block_diag(*(o.L for o in obs.obs.values()),np.eye(2))
        v = obs.obs["MIRI"]
        y,names = [],[]
        for src,k in labels:
            d,f,g = profile(src,k,obs)
            label,z,u,_,_ = joint_check.basis(d,f,k)
            np.testing.assert_allclose(z@z,g["cost"],atol=1.e-6)
            r, = scan(chol,chol@u,rows,(chol@z)[:,None],v.wave,n)
            name = src+"/"+k if items else k
            names.append(name)
            seen.add(name)
            report["local/"+name] = dict(r,fit=label)
            y.append(v.L@z[rows])
            print(src,label,r["placed"],r["joint"],r["ratio"]["joint"],flush=True)
        fixed = scan(v.L,np.zeros((58,0)),np.arange(58),np.stack(y,axis=1),v.wave,n)
        for name,r in zip(names,fixed,strict=True):
            report["fixed/"+name] = r
    assert len(seen)==len(entries)
    return report


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    mode,n,*items = sys.argv[1:]
    result = reductions(int(n)) if mode=="products" else refits(mode,int(n),items)
    out.with_name("scatter.json").write_text(json.dumps(result,allow_nan=False))
    out.write_text(json.dumps(dict(summary=f"MIRI scatter in {mode}. Check both tails with {n} simulations and retain all reductions separately.")))
