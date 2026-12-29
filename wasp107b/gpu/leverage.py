"""Local parameter support and forecast differences on the same photons."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
from scipy.linalg import svd

from forecast import read
from grid import geometry, GASES
from model import NAMES,SCALE
from observations import inputs, matched, means, Observation, total
from training import cloud_pressure


def covariance(obs,jac,free=None):
    j = obs.white(obs.observe(jac))*SCALE[:12]
    design = np.vstack([j,np.eye(12)[10:]])
    if free is None:
        free = np.arange(12)
    u,s,vt = svd(design[:,free],full_matrices=False)
    assert s[-1]>s[0]*1.e-12
    root = np.zeros((12,len(s)))
    root[free] = (vt.T/s)*SCALE[free,None]
    return root@root.T


def quantities(fit,g):
    p = fit["uniform_p"]
    art = geometry(np.array([1860.,3700.]),len(fit["pressure"]))
    db = [SimpleNamespace(molmass=float(np.load("work/gpu/db"+("CO2def" if key=="CO2" else key)+"/mdb.npz")["molmass"]))
          for key in GASES]
    level = lambda q:np.log10(cloud_pressure(art,db,q))
    h = 1.e-4*SCALE
    pc = np.array([(level(p+z)-level(p-z))/(2.*h[i]) for i,z in enumerate(np.diag(h)[:12])])
    ident = np.eye(12)
    rows = np.vstack([ident,pc,ident[5]-ident[4],ident[6]-ident[3],ident[4]-ident[3],ident[7]-ident[3]])
    labels = (*NAMES[:12],"log_Pc","CO/CO2","CH4/H2O","CO2/H2O","SO2/H2O")
    return labels,rows,level(p)


def measure(g,fit):
    jac = fit["uniform_native_jac"]
    labels,Q,lp = quantities(fit,g)
    info = {}
    for kind in ("base","correlated","formal","broad"):
        c = total(g,kind)
        for cut in (0.,.99):
            bins,cols = matched(g,cut)
            compress = means(g,c,bins)
            native = Observation(np.zeros(len(c)),c,g["wave"],mask=cols)
            result = {}
            for key,free in (("free",np.arange(12)),("fixed_star_mass",np.arange(10)),
                              ("fixed_cloud",np.delete(np.arange(12),2)),
                              ("fixed_radius",np.arange(1,12)),("fixed_T",np.delete(np.arange(12),1))):
                cb,cn = (Q@covariance(obs,jac,free)@Q.T for obs in (compress,native))
                sb,sn = np.sqrt(cb.diagonal()),np.sqrt(cn.diagonal())
                assert np.all(sn<=sb+1.e-6)
                result[key] = {k:dict(compressed=a,native=b,
                                      gain=float((a/b)**2) if b>0 else None,
                                      paired_sd=float(np.sqrt(max(a*a-b*b,0.))))
                               for k,a,b in zip(labels,sb,sn)}
                if key=="free":
                    result["compressed_correlation"] = (cb/np.outer(sb,sb)).tolist()
                    result["native_correlation"] = (cn/np.outer(sn,sn)).tolist()
            info[kind+("_strict" if cut else "")] = result
    return dict(quantities=labels,log_cloud_bar=lp,cases=info)


if __name__=="__main__":
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    dest = Path(os.environ["MCEG_RESULT"])
    report = measure(inputs(),read("isoMeans/fits.npz"))
    dest.with_name("leverage.json").write_text(json.dumps(report,indent=2))
    rows = report["cases"]["correlated"]["free"]
    for name in ("T_mbar_K","log_Pc","CO","CH4","CO/CO2","CH4/H2O"):
        print(name,rows[name])
    metrics = {k:dict(value=v["gain"],unit="information ratio") for k,v in rows.items()}
    dest.write_text(json.dumps(dict(summary="Paired local information and nuisance sensitivities at the compressed isotope fit.",metrics=metrics)))
