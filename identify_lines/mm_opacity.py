"""Restore the weak lines in MM or CoYuTe and compare the two MM releases."""

import sys

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from mm_lines import alternatives
from trace_opacity import DIR,LISTS,Order,absorption,partition


def weak(blocks,gas="CH4"):
    bins = [dict(np.load(f"data/{gas}_{b}_weak.npz")) for b in blocks]
    temp,q = bins[0]["temp"],bins[0]["q"]
    for f in bins:
        np.testing.assert_array_equal(f["temp"],temp)
        np.testing.assert_array_equal(f["q"],q)
    nu,j = [np.concatenate([f[k] for f in bins]) for k in ("nu","j")]
    s = np.concatenate([f["s"] for f in bins],axis=1)
    pf = partition(str(DIR/LISTS[gas]))
    np.testing.assert_allclose(q,np.interp(temp,*pf))
    # Interpolate log(S Q) in reciprocal temperature. Withhold 1430 K.
    test = temp==1430.
    use = np.flatnonzero(~test)[::-1]
    spline = PchipInterpolator(1./temp[use],np.log(s[use]*q[use,None]),extrapolate=False)
    def table(t):
        return np.exp(spline(1./t))/np.interp(t,*pf)
    err = abs(table(1430.)-s[test][0]).sum()/s[test].sum()
    assert err<.02,err
    # Natural widths of these extremely weak lines are neglected.
    d = pd.DataFrame(dict(nu=nu,jl=j,A=0.,el=0.,g=1.))
    return d,table,err


def build(m,blocks,version):
    gas,ppm = ("NH3",2.) if version=="NHfull" else ("CH4",20.)
    data,table,err = weak(blocks,gas)
    if version=="MM2024":
        strong = pd.concat([pd.DataFrame(dict(np.load(f"data/CH4_{b}.npz"))) for b in blocks],
                           ignore_index=True)
        old = alternatives(strong,dict(np.load("data/mm_rel.npz")))
        old["nu"],old["el"] = old.old,old.old_el
    rows = []
    for c in "AB":
        o = Order(c,m)
        ref = dict(np.load(f"data/trace{gas}_{m}_{c}.npz"))
        np.testing.assert_array_equal(o.grid,ref["grid"])
        if version=="MM2024":
            # Use the same strong-line membership as in the 2026 calculation.
            prior = ref["full"]
            precise = old.old_unc<=.01
            ref["precise"] = absorption(o,"CH4",old[precise])
            ref["other"] = absorption(o,"CH4",old[~precise])
            ref["full"] = ref["precise"]+ref["other"]
            offset = 1.e-6*(ref["full"]-prior)
        else:
            assert version in ("MMfull","NHfull")
            offset = np.zeros_like(o.tau)
        rest = absorption(o,gas,data,table=table)
        row = dict(component=c,order=m,version=version,groups=len(data),error1430=err)
        for t in (900,1300,1800):
            i = np.argmin(abs(o.bg["temp"]-t))
            row["fraction"+str(t)] = rest[i].sum()/(rest[i]+ref["full"][i]).sum()
        # Common VMRs are only diagnostics on the background.
        flux = o.tau+ppm*1.e-6*ref["full"]
        f = o.observe(o.emit(flux),o.p)
        loss = o.observe(o.emit(flux+ppm*1.e-6*rest),o.p)-f
        row.update(max_loss=abs(loss).max(),std_loss=np.std(loss),
                   max_shift=abs(o.observe(o.emit(flux-ppm*offset),o.p)-f).max())
        print(row,flush=True)
        rows.append(row)
        ref["other"] += rest
        ref["full"] += rest
        ref["weak"] = rest
        np.savez_compressed(f"trace{version}_{m}_{c}.npz",**ref)
    pd.DataFrame(rows).to_csv(f"trace{version}_{m}_check.csv",index=False,float_format="%.10g")


if __name__=="__main__":
    version,m,*blocks = sys.argv[1:]
    build(int(m),list(map(int,blocks)),version)
