"""Bounds on relative transit slopes and localized band contrasts."""
import json
import os
import sys
from pathlib import Path

import jax
import numpy as np
from exojax.rt.planck import piB
from scipy.linalg import solve_triangular

from overlap import compare
from passbands import U, Sample, layout, WINDOWS
from trial import digest

METHOD = U/"depot/methods/stellar_contamination_bound"
assert digest(METHOD/"contamination.py")=="c3e62946bdd68ecfdb7f948aaa5b4512f92e2aebbb23ca6c40dfa1f8e4134a1f"
sys.path.insert(0,str(METHOD))
from contamination import envelope


def response(weights,models,star):
    use = abs(weights)>1.e-12
    h,m,r = weights[use],models[use],star[use]
    effect = {}
    for limit in [.03,.05,.10,.20]:
        q = [[0.,limit]]*r.shape[1]
        low = envelope(-h,m,r,q,q,intervals=256)
        high = envelope(h,m,r,q,q,intervals=256)
        effect[str(limit)] = np.stack([-low.upper,high.upper],axis=1)
        assert max(np.max(low.upper-low.sampled),np.max(high.upper-high.sampled))<.3
    return effect


def run(*solutions):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    star = dict(np.load(U/"uIP/stellar.npz"))
    groups,wave = layout()
    models = {"flat":np.full(len(wave),20500.)}
    for item in solutions:
        job,family = item.split("/")
        with np.load(U/job/"fits.npz") as f:
            models[item] = f[str(f[family+"_best"])+"_y"]
    m = np.stack(list(models.values()),axis=1)
    records = {}
    for mode in ("all","sing"):
        obs = Sample(mode=mode,omit={"F322W2":[(0.,2.90),(3.70,6.)],"F444W":[(4.97,6.)]})
        for k in ("F322W2","F444W"):
            operators = {}
            fits = compare(obs,k,"G395H",models,weights=operators)
            assert len(operators)==2
            bound = [response(h,m[i],star["ratios"][i]) for i,h in operators.values()]
            row = dict(slope=fits["flat"]["slope_ppm_um"],sd=fits["flat"]["slope_sd"],
                       predicted=[fits["flat"]["slope_ppm_um"]-fits[s]["slope_ppm_um"] for s in models])
            for key in bound[0]:
                row[key] = (bound[0][key]+bound[1][key]).tolist()
            records[k+mode] = row
            print(k,mode,round(row["slope"],1),np.round(row["0.1"][0],2),flush=True)
    windows = {}
    obs = Sample(cut="science",level="poly")
    for k,spans in WINDOWS.items():
        o = obs.obs[k]
        i = obs.ix[k][o.mask]
        x = obs.remove[k]
        for l,r in spans:
            test = o.white(((o.wave>=l)&(o.wave<=r)).astype(float))
            h = solve_triangular(o.L.T,test-x@(x.T@test))
            h /= h[h>0].sum()
            np.testing.assert_allclose(h@obs.design[k],0.,atol=1.e-8)
            record = dict(target=h@o.data,sd=np.linalg.norm(o.L.T@h),planet=(h@m[i]).tolist())
            for key,pair in response(h,m[i],star["ratios"][i]).items():
                record[key] = pair.tolist()
            windows[k+str(l)] = record
    # Order of magnitude only. Uniform blackbody disks at channel centers.
    night = {}
    for t in [500.,700.,1000.,1500.]:
        rho = .022*np.asarray(piB(t,1.e4/wave)/piB(4400.,1.e4/wave))
        shift = -20500.*rho/(1.+rho)
        night[int(t)] = {k:[float(min(shift[ix])),float(max(shift[ix]))]
                          for k,ix in groups.items() if k in ("SOSS","MIRI","F322W2","F444W","G395H")}
    out.with_name("bounds.json").write_text(json.dumps(dict(names=list(models),slopes=records,
                windows=windows,nightside_ppm=night),indent=2))
    out.write_text(json.dumps(dict(summary="PHOENIX coverage envelopes using ExoDepot. Covers one temperature per visit at a time. Night-side blackbody estimates are illustrative.",
        metrics=dict(night_1000=dict(value=night[1000]["MIRI"][0],unit="ppm")))))


if __name__=="__main__":
    run(*sys.argv[1:])
