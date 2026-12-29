"""Paired sensitivity and coverage under identical incident spectra and noise draws."""
import json
import os
from pathlib import Path

import jax
import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.special import ndtri

from criteria import rate
from exojax.utils.information import orthramp_gaussian
from forecast import read, alternatives, omissions
from model import NAMES, SCALE
from observations import inputs, matched, total, Observation, TARGETS

N = 250000


def operators(g,c):
    rows,columns = matched(g)
    assert np.array_equal(columns,g["use"])
    b = g["b"]
    weighted = b/np.diag(c)
    shifted = []
    for d in (False,True):
        k = (g["bwave"]>3.77)==d
        edges = np.r_[0.,(g["blo"][k]+g["bhi"][k])/2.,10.]
        area = np.minimum(edges[1:,None],g["hi"])-np.maximum(edges[:-1,None],g["lo"])
        area = np.maximum(area,0.)*(g["d"]==d)*columns
        shifted.extend(area[area.sum(1)>0.])
    shifted = np.stack(shifted)
    shifted /= shifted.sum(1)[:,None]
    # At a chip gap the shifted edges can generate duplicate single-column means.
    _,r,piv = qr(shifted.T,pivoting=True,mode="economic")
    shifted = shifted[np.sort(piv[abs(r.diagonal())>1.e-10])]
    assert np.array_equal(shifted.sum(0)>0.,columns)
    obs = {}
    for key,rows in (("published_edges",b),("weighted",weighted/weighted.sum(1)[:,None]),
                     ("half_bin",shifted)):
        obs[key] = Observation(np.zeros(len(rows)),rows@c@rows.T,rows@g["wave"],rows)
    obs["native"] = Observation(np.zeros(len(c)),c,g["wave"],mask=columns)
    return obs


def estimate(obs,signal,jac,gas):
    # A row acting on the original columns and two external Gaussian measurements.
    f = obs.white(obs.observe(signal))
    j = obs.white(obs.observe(jac))*SCALE[:12]
    fit = orthramp_gaussian(np.zeros(len(f)),np.delete(j[:,:10],NAMES.index(gas),axis=1),
                            f[:,None],np.ones(len(f)),gaussian_modes=j[:,10:])
    q = float(fit["q"][0])
    v = np.asarray(fit["normal_responses"])[:,0]/q
    w = solve_triangular(obs.L.T,v[:-2],lower=False)
    row = np.zeros(len(jac))
    if obs.project is None:
        row[obs.mask] = w
    else:
        row = obs.project.T@w
    np.testing.assert_allclose(row@signal,1.,atol=1.e-6)
    return np.r_[row,v[-2:]],q


def light_curves(g,signal):
    # Use synthetic limb and time designs at the common radius. No fitted depth is used.
    x = dict(np.load("work/noise2/scores.npz"))
    block = g["block"]+5*g["d"]
    recovered = np.empty_like(signal)
    for j,design in enumerate(x["fit"]):
        k = block==j
        w = 1./x["error"][k].astype(float)**2
        normal = design@(w[:,:,None]*design.T)
        influence = (np.linalg.inv(normal)[:,0]@design)*w
        test = signal[k,None]*design[0]+100.*design[1]+10.*design[2]
        recovered[k] = (influence*test).sum(1)
    err = float(abs(signal-recovered).max())
    assert err<1.e-7
    return err


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    ref = read("isoMeans/fits.npz")
    precise = read("fineIso/depths.npz")
    c = total(g,"correlated")
    obs = operators(g,c)
    rng = np.random.default_rng(1072503)
    report,metrics = {},{}
    for gas,key in zip(TARGETS,("uniform","CH4step")):
        jac = ref[key+"_native_jac"]
        signal = precise[key]-precise[key+"_without_"+gas]
        a,q = zip(*(estimate(item,signal,jac,gas) for item in obs.values()))
        a,q = np.stack(a),np.asarray(q)
        u,ext = a[:,:-2],a[:,-2:]
        changes = alternatives(gas,precise,False)
        off,_ = omissions(gas,changes,jac,False)
        mismatch = {k:(u@off[:,i],u@y) for i,(k,y) in enumerate(changes.items())
                    if k in ("zero","cloud","partial","spot","ip_blue","ip_narrow","principal","strict")}
        err = light_curves(g,signal)
        result = dict(names=list(obs),q=q.tolist(),light_curve_max_ppm=err,scenarios={})
        for scenario in ("correlated","base","formal","broad","ld"):
            cov = u@total(g,scenario)@u.T+ext@ext.T
            if scenario=="correlated":
                np.testing.assert_allclose(np.diag(cov)*q,1.,rtol=1.e-7)
            noise = rng.multivariate_normal(np.zeros(len(obs)),cov,N,check_valid="raise")
            trials = {}
            for name,(base,full) in mismatch.items():
                if scenario!="correlated" and name!="zero":
                    continue
                records = {}
                for amp in (0.,.5,1.,2.):
                    bias = base+amp*(full-base)
                    estimates = amp+bias+noise
                    power = estimates*np.sqrt(q)>ndtri(.998)
                    z = abs(estimates-amp)*np.sqrt(q)
                    records[str(amp)] = dict(bias=bias.tolist(),power=[rate(a) for a in power.T],
                        coverage68=[rate(a) for a in (z<1.).T],coverage95=[rate(a) for a in (z<ndtri(.975)).T],
                        native_only=rate(power[:,-1]&~power[:,0]),bins_only=rate(power[:,0]&~power[:,-1]))
                trials[name] = records
            result["scenarios"][scenario] = dict(cov=cov.tolist(),trials=trials)
        result["amplitude80"] = ((ndtri(.998)+ndtri(.8))/np.sqrt(q)).tolist()
        report[gas] = result
        metrics[gas] = dict(value=float(q[-1]/q[0]),unit="information ratio")
        print(gas,"q",q,"threshold",result["amplitude80"],flush=True)
    out.with_name("recovery.json").write_text(json.dumps(report,indent=2))
    out.write_text(json.dumps(dict(summary="Paired OrthRAMP recovery, coverage and bin phase checks complete.",
                                  metrics=metrics)))


if __name__=="__main__":
    run()
