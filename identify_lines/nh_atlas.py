"""Estimate effective NH3 positions in the two published single-gas curves."""

import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from ammonia import replace
from check_atlas import C
from exojax.postproc.spin_rotation import convolve_rigid_rotation
from profiles import fwhm
from t6_trace import Column
from trace_opacity import absorption, read

SITE = 2.18466


def variants(o):
    # All versions share the same retained line IDs and Einstein coefficients.
    states = dict(np.load("data/coyute.npz"))
    d = read("NH3",o.grid)
    current = replace(d,states,"current")
    np.testing.assert_allclose(current.nu,d.nu,atol=1.e-7,rtol=0.)
    def depth(lines):
        return 1.e-6*absorption(o,"NH3",lines)
    old = replace(d,states,"old")
    opacity = dict(initial=depth(replace(d,states,"initial")),current=depth(d))
    lab = pd.read_csv("mceg/evidence/lab_lines.csv")
    group = old.reset_index().merge(lab[["u","l","direct"]],on=["u","l"],validate="1:1")
    assert len(group)==6
    pair = group.u.isin([1373115,1947768])
    # Separate MODIT meshes for the two groups avoid subtraction noise.
    bg = depth(old.drop(group["index"]))
    a,b = group[pair],group[~pair]
    da,db = depth(a),depth(b)
    opacity["old"] = bg+da+db
    opacity["pair"] = bg+depth(a.assign(nu=a.direct))+db
    opacity["others"] = bg+da+depth(b.assign(nu=b.direct))
    return opacity


def test(c,m):
    o = Column(dict(np.load(f"data/op_{c}{m}.npz")))
    # Native abscissae and global velocities printed on Figures 6 and 7.
    fig,rv,spin = (6,16.7,13.9) if c=="A" else (7,20.4,24.9)
    w,gas = np.loadtxt(f"data/fig{fig}_panel_b_single_molecule_spectra.txt",usecols=[0,4],unpack=True)
    rest = w/(1+rv/C)
    nu = 1.e4/rest
    domain = (nu>o.grid[0]*np.exp(85./C))&(nu<o.grid[-1]*np.exp(-85./C))
    nu = nu[domain]
    y = np.log(gas[domain])
    v = C*np.log(rest[domain]/SITE)
    keep = np.ones_like(v,bool)
    for site in pd.read_csv("table4.csv").rest_um:
        keep &= abs(C*np.log(rest[domain]/site))>110.
    core = abs(v)<55.
    assert core.sum()>=40 and keep.sum()>1200 and not (keep&core).any()
    x = np.polynomial.legendre.legvander((v-v.mean())/np.ptp(v)*2.,3)
    local = np.column_stack([np.ones(core.sum()),v[core]/55.])
    step = C*np.log(o.grid[1]/o.grid[0])
    u = np.arange(-int(65./step),int(65./step)+1)*step
    ip = np.exp(-4*np.log(2)*(u/fwhm(SITE))**2)
    rot = np.asarray(convolve_rigid_rotation(ip,u,spin))
    rot = rot/rot.sum()
    depths = variants(o)
    rows,samples = [],[]
    for free in [False,True]:
        def residual(p,key):
            ppm,pressure,contrast = np.exp(p[:3])
            tau = o.bg["cia"]+o.bg["cloud"]/pressure**2+ppm*depths[key]
            flux = np.convolve(o.emit(tau),rot,mode="same")
            shift = p[3] if free else 0.
            log = np.log(np.interp(nu*(1+shift/C),o.grid,flux))
            dy = y-contrast*(log-log.mean())
            return dy-x@np.linalg.lstsq(x[keep],dy[keep],rcond=None)[0]
        fitted = {}
        for key in depths:
            if key in ("pair","others"):
                sol = fitted["old"]
            else:
                n = 4 if free else 3
                a,b = np.log([.001,1.,.1]),np.log([200.,80.,15.])
                sol = least_squares(lambda p:residual(p,key)[keep],np.log([2.,6.,1.,1.])[:n],
                                    bounds=(np.r_[a,-3.][:n],np.r_[b,3.][:n]),ftol=1.e-8)
                assert sol.success,sol.message
                fitted[key] = sol
            r = residual(sol.x,key)
            z = r[core]-local@np.linalg.lstsq(local,r[core],rcond=None)[0]
            record = dict(component=c,order=m,free_rv=free,version=key)
            rows.append(dict(**record,controls=keep.sum(),core=core.sum(),ppm=np.exp(sol.x[0]),
                pressure=np.exp(sol.x[1]),contrast=np.exp(sol.x[2]),dv=sol.x[3] if free else 0.,
                bounds=np.count_nonzero(sol.active_mask),rms=np.std(r[keep]),
                raw=np.sqrt(np.mean(r[core]**2)),shape=np.std(z)))
            samples.append(pd.DataFrame(dict(**record,v=v[core],residual=r[core],shape=z,log_gas=y[core])))
            print(c,m,free,key,np.std(r[keep]),np.std(z),flush=True)
    return pd.DataFrame(rows),pd.concat(samples)


if __name__=="__main__":
    name,order = sys.argv[1:]
    runs = [test(c,int(order)) for c in "AB"]
    for kind,parts in zip(["fits","profiles"],zip(*runs)):
        pd.concat(parts).to_csv(name+"_"+kind+".csv",index=False,float_format="%.12g")
