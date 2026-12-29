"""Integrate the same projected area fraction in five spent transits."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import logsumexp

from errors import selected
from marginal import spots
from passbands import U, VISITS
from solve import activity

sys.path.insert(0,str(U/"depot"))
from methods.mixture_amplitude.mixture import log_ratio
from methods.uniform_amplitude.amplitude import log_average


def sector_inputs():
    info = json.loads((U/"uFixedBulk/manifest.json").read_text())
    rows,planets = [],[]
    with np.load(U/"uFixedBulk/planets.npz") as bank:
        for name,rich in (("CH4",-6.14),("CH4",-6.03),("CS2",-6.)):
            spec = info[name]
            y = bank[name]
            base,high = [y[2+spec["values"].index(v)] for v in (-30.,rich)]
            for k,label in enumerate(spec["names"]):
                rows.append([name,rich,label,k>=spec["split"]])
            planets.append(np.stack([base,high-base]))
    return rows,np.concatenate(planets,axis=1)


def block(planets,sample,key,order):
    ix,v = sample.ix[key],sample.obs[key]
    f,lw = spots(order)
    c = activity(3400)[1][ix,None]
    star = (1.-np.minimum(f,0.)*c)/(1.+np.maximum(f,0.)*c)
    left,s,right = np.linalg.svd(star,full_matrices=False)
    u,h = left[:,:8],s[:8,None]*right[:8]
    np.testing.assert_allclose(u@h,star,atol=1.e-12,rtol=0.)
    x = planets[:,:,ix].transpose(2,0,1)
    projected = v.white(v.observe((x[...,None]*u[:,None,None,:]).reshape(len(ix),-1)))
    base,signal = projected.reshape(len(v.data),2,len(x[0,0]),-1).transpose(1,2,0,3)
    residual = v.white(v.data)[None,:,None]-base@h
    d = signal@h
    b = np.einsum("ijk,ijk->ik",residual,d)
    q = np.einsum("ijk,ijk->ik",d,d)
    m = lw-.5*(np.einsum("ijk,ijk->ik",residual,residual)+v.logdet+len(v.data)*np.log(2.*np.pi))
    for i in (0,len(b)//2,len(b)-1):
        for j in (0,order,-1):
            for a in (0.,.5,1.):
                y = (x[:,0,i]+a*x[:,1,i])*star[:,j]
                np.testing.assert_allclose(m[i,j]+a*b[i,j]-.5*a*a*q[i,j],v.logp(y)+lw[j],
                                           atol=1.e-7,rtol=0.)
    return np.stack((b,q,m))


def compare(blocks,n):
    b,q,m = np.stack(blocks,axis=2)
    m = m-logsumexp(m,axis=-1,keepdims=True)
    separate = logsumexp(m+log_average(b,q),axis=-1)
    full = logsumexp(m+b-.5*q,axis=-1)
    def average(low=0.,start=0):
        return np.concatenate([log_ratio(*[x[i:i+6,start:] for x in (b,q,m)],lower=low,order=n)
                               for i in range(0,len(b),6)])
    shared = average()
    for k in range(len(blocks)):
        one = log_ratio(*[x[:,k:k+1] for x in (b,q,m)],order=n)
        np.testing.assert_allclose(one,separate[:,k],atol=1.e-6,rtol=0.)
    return np.column_stack((shared,full.sum(1),shared-separate.sum(1),
                            .5*np.exp(average(.5)-shared),average(start=1),separate))


def run(order):
    out = Path(os.environ["MCEG_RESULT"])
    rows,y = sector_inputs()
    values = {}
    g = {mode:block(y,selected("Edge-"+mode),VISITS[0],order)
         for mode in ("native","means","sing","full")}
    for law,rules in (("Average",("Quoted","Edge","Transfer")),("Edge",("Edge",)),("Three",("Three-full",))):
        ext = [np.concatenate([block(y,selected(rule),k,order) for rule in rules],axis=-1)
               for k in VISITS[1:]]
        for mode in (("full",) if law=="Three" else ("native","means","sing")):
            tag = law+"-"+mode
            values[tag] = compare([np.tile(g[mode],(1,1,len(rules))),*ext],order//2)
            print(tag,np.round(np.median(values[tag][:,:4],axis=0),4),flush=True)
        if law!="Three":
            for mode in ("means","sing"):
                # Column 5 is G395H alone, which changes along with the joint scores.
                other = [4,6,7,8,9]
                np.testing.assert_allclose(values[law+"-native"][:,other],
                                           values[law+"-"+mode][:,other],atol=1.e-7,rtol=0.)
    metrics = dict(rows=rows,keys=["shared","full","versus_independent","above_half","four",*VISITS])
    if len(sys.argv)>2:
        with np.load(U/sys.argv[2]/"integrals.npz") as old:
            errors = {k:float(abs(old[k]-v).max()) for k,v in values.items()}
        metrics["order_errors"] = errors
        print(errors,flush=True)
    np.savez(out.with_name("integrals.npz"),**values)
    out.with_name("cases.json").write_text(json.dumps(metrics))
    out.write_text(json.dumps(dict(summary="A shared sector fraction on fixed ExoJAX planets. Check quadrature and background dependence.")))


if __name__=="__main__":
    run(int(sys.argv[1]))
