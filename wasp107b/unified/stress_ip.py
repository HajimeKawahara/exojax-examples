"""Evaluate the recorded differential slopes under perturbed ExoJAX responses."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix

from detector import matrix
from exact import Mass
from grid import geometry,wavenumber_grid
from instruments import project
from isotopes import partition
from leakage import BOOK,GRID,W,operators
from model import atmosphere
from opacity import GASES
from passbands import U,Sample,arrays
from planet import matrix as read_xs
from solve import best,contamination


def planets(nu):
    art = geometry(nu,GRID["nl"])
    masses = [GRID["files"][k]["mass"] for k in GASES[:7]]
    trans = atmosphere(art,[Mass(m) for m in masses])
    @jax.jit
    def model(p,xs):
        main,minor,bulk = partition(p,jnp.ones((7,GRID["nl"])),jnp.ones(2),jnp.array(masses))
        return trans(p,main,xs[:7],tuple(zip(xs[7:],minor)),bulk)
    for job,key,temp in (("uBase","native",0),("uBase","poly",0),
                         ("uStars","native3400",3400),("uStars","poly3000",3000)):
        r = best(job,key)
        with ThreadPoolExecutor(4) as pool:
            xs = tuple(pool.map(lambda k:read_xs("uMidGrid",k,r.p[1]),GASES))
        spec = np.asarray(model(r.p[:15],xs))
        del xs
        y = r.y/contamination(r.p,temp) if temp else r.y
        yield key,(spec,y)


def camera(k,nu,start=2.81):
    e = arrays()[-1][k][0]
    keep = e.mean(0)>=start
    w = e.mean(0)[keep]
    power = np.polyval([3.35,-41.9,95.5,536.,-240.],w)
    order = max(40,int(np.ceil(6.*max((e[1]-e[0])[keep]*power/w))))
    for name,shift,scale in [("nominal",0.,1.),("wide",0.,.85),("narrow",0.,1.15),
                             ("red",.001,1.),("blue",-.001,1.),
                             ("redQuarter",.00375,1.),("blueQuarter",-.00375,1.)]:
        ix,a = project(nu,None,e[:,keep]+shift,power*scale,order=order)
        col = ix[:,None]+np.arange(a.shape[1])
        yield name,keep,csr_matrix((a.ravel(),col.ravel(),np.arange(len(a)+1)*a.shape[1]),
                                    shape=(len(a),len(nu)))


def main(source="uLeak"):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    weights = dict(np.load(U/source/"weights.npz"))
    info = json.loads((U/source/"leakage.json").read_text())
    g,_,pub,_ = arrays()
    nu = wavenumber_grid(*GRID["limits"],BOOK["nx"],xsmode="premodit")[0]
    np.testing.assert_allclose(W,1.e4/nu,rtol=1.e-12,atol=0.)
    high = dict(planets(nu))
    rows = {}
    for k in ("F322W2","F444W"):
        a,b = (2.85,3.75) if k=="F322W2" else (3.80,5.05)
        use = (W>=a)&(W<=b)
        for mode in ("native","means","sing"):
            tag = k+mode
            y,c,x,r,left,right = operators(k,mode)
            obs = Sample(mode=mode,subset=(k,"G395H"))
            h = weights[tag+"_1000"]
            u,v = obs.obs.values()
            first = np.zeros(len(u.data))
            first[left] = h[:len(left)]
            last = np.zeros(len(v.data))
            last[right] = h[len(left):]
            if v.project is not None:
                last = v.project.T@last
            else:
                padded = np.zeros_like(v.mask,dtype=float)
                padded[v.mask] = last
                last = padded
            model = {}
            for key,(d,m) in high.items():
                actual = np.r_[u.observe(m[obs.ix[k]])[left],v.observe(m[obs.ix["G395H"]])[right]]
                np.testing.assert_allclose(r@d,actual,atol=1.e-5,rtol=0.)
                model[key] = dict(rms=float(d[use].std()),half_range=np.ptp(d[use])/2.,leakage=h@actual)
            rows[tag] = dict(k=k,mode=mode,first=first,last=last,lo=a,hi=b,
                             residual=(r.T@h)[use],model=model,cam={},spec={})
        for name,keep,m in camera(k,nu):
            for mode in ("native","means","sing"):
                data = rows[k+mode]
                z = data["first"][keep]@m
                assert not z[~use].any()
                data["cam"][name] = z[use]
    cases = ["base","quarter","outside","plus","minus","wide","narrow","smooth","red","blue"]
    for public in (False,True):
        kw = dict(public=(pub["wave"],pub["width"]),order=16) if public else {}
        for change in cases:
            m = matrix(nu,g,variant=change,**kw)
            for row in rows.values():
                if (row["mode"]=="sing")!=public:
                    continue
                z = row["last"]@m
                use = (W>=row["lo"])&(W<=row["hi"])
                assert not z[~use].any()
                row["spec"][change] = z[use]
            print(public,change,flush=True)
    result = {}
    for key,row in rows.items():
        tab = {}
        for a,x in row["cam"].items():
            for b,y in row["spec"].items():
                u = x+y
                if a=="nominal" and b=="base":
                    np.testing.assert_allclose(u,row["residual"],atol=2.e-12,rtol=0.)
                assert abs(u.sum())<1.e-7
                tab[a+"_"+b] = dict(box=np.abs(u).sum(),rms=np.linalg.norm(u)*np.sqrt(len(u)))
        z = info[key]["results"]["1000"]
        result[key] = dict(planet=row["model"],lo=row["lo"],hi=row["hi"],operators=tab,
                           max_bound=max(b["rms"] for b in tab.values())*1000,
                           clearance=abs(z["slope"])-3*z["sd"])
    out.with_name("robust.json").write_text(json.dumps(result,indent=1))
    out.write_text(json.dumps(dict(summary="Perturb the response at fixed detector weights. Check direct high-resolution spectra against the saved predictions.")))


if __name__=="__main__":
    main(*sys.argv[1:])
