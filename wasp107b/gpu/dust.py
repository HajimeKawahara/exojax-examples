"""Exploratory MgSiO3 sensitivity in the extended, already released MIRI band."""
import json
import os
from pathlib import Path
import sys

import jax.numpy as jnp
import numpy as np

from forecast import ROOT,read
from joint import Joint,compile_grid,released
from miri import spectra
from model import LOW,HIGH
from observations import inputs
from particle import database,components
from retrieval import fit,output_metrics

SIZES = [2,4,6,8]


def particles():
    pdb = database(ROOT/"silicate")
    pdb.load_miegrid()
    sizes = np.asarray(pdb.rg_arr)[SIZES]
    def attach(art,phys):
        # Store the fixed size index and log mass fraction in unused slots.
        # Use the same column mass conversion as the library validation.
        xs,v = map(jnp.stack,zip(*(components(art,pdb,r) for r in sizes)))
        def transit(p,f,x,extra,bulk):
            i = p[12].astype(int)
            dust = (xs[i],bulk[0]*v[i]*10.**p[13])
            return phys(p.at[13].set(0.),f,x,extra+(dust,),bulk)
        return transit
    return sizes,attach


def extended():
    data = released()
    label,*other = next(spectra(extended=True))
    assert label=="Welbanks"
    data["MIRI"] = tuple(other)
    return data


def run(seed,grid,modes):
    out = Path(os.environ["MCEG_RESULT"])
    start = read(seed+"/fits.npz")
    reference = read("isoNative/fits.npz")
    g,data = inputs(),extended()
    obs = {case:Joint(g,np.load(ROOT/"score/released.npy"),data,case) for case in modes.split(",")}
    temps = list(map(int,grid.split(",")))
    size,attach = particles()
    tables,pred,pressure = compile_grid(temps,g,data,attach=attach)
    np.testing.assert_array_equal(pressure,reference["pressure"])
    lo,hi = LOW.copy(),HIGH.copy()
    lo[13],hi[13] = -14.,-2.5
    info,values,results = {},dict(radii_um=size*1.e4),{}
    for t in temps:
        xs = tuple(map(jnp.asarray,tables.pop(t)))
        def calc(p):
            return np.asarray(pred(p,reference["uniform_f"],xs))
        for case,d in obs.items():
            for i in [-1,*range(len(size))]:
                tag = case+"_"+("smooth" if i==-1 else "dust"+str(i))
                label = tag+"_"+str(t)
                p = start.get(case+"_uniform_best",start["columns_uniform_best"]).copy()
                p[3:10] = np.maximum(p[3:10],-8.)
                p[1],p[12],p[13] = t,max(i,0),-30. if i<0 else -6.5
                free = [0,*range(2,12),14]+([13] if i>=0 else [])
                sol = fit(d,calc,p,free,bounds=(lo,hi),name=label)
                if i>=0:
                    p = results[case+"_smooth_"+str(t)].p.copy()
                    p[3:10] = np.maximum(p[3:10],-8.)
                    p[12],p[13] = i,-8.
                    alt = fit(d,calc,p,free,bounds=(lo,hi),name=label+"_second")
                    values[label+"_spread"] = abs(sol.cost-alt.cost)
                    if alt.cost<sol.cost:
                        sol = alt
                if not sol.status:
                    sol = fit(d,calc,sol.p,free,bounds=(lo,hi),name=label+"_retry")
                sol.pack(values,label)
                results[label] = sol
                info[label] = dict(cost=sol.cost,chi=d.costs(sol.y),df=d.df,status=int(sol.status),
                               loading=10.**sol.p[13],radius_um=(size[i]*1.e4 if i>=0 else None))
                values[tag+"_best"] = min((s for k,s in results.items() if k.startswith(tag+"_")),key=lambda x:x.cost).p
                np.savez(out.with_name("fits.npz"),**values)
                out.with_name("visits.json").write_text(json.dumps(info,indent=2))
    out.write_text(json.dumps(dict(summary="ExoJAX MgSiO3 over a smooth aerosol. Compare size, continuum and gas sensitivities in the longer MIRI table after release.",
                       metrics=output_metrics(results))))


if __name__=="__main__":
    run(*sys.argv[1:])
