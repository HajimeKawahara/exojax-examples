"""Score a locked forecast once. All gas comparisons use identical data."""
import csv
import json

import numpy as np
from scipy.special import ndtr

from detail import Detail, paired, quantiles
from forecast import ALPHA
from likelihood import training
from measure import CASES, GASES
from posterior import draws, MODELS
from run import digest, WORK


def table(out, name, keys, rows):
    with (out/name).open("x") as stream:
        writer = csv.writer(stream,lineterminator="\n")
        writer.writerow(keys.split())
        writer.writerows(rows)


def read_forecast(root):
    manifest = json.loads((root/"freeze.json").read_text())
    for name, pin in manifest["files"].items():
        if digest(root/name) != pin:
            raise ValueError(f"Changed registration {name}")
    for job, pin in manifest["jobs"].items():
        if digest(WORK/job/"replay.json") != pin:
            raise ValueError(f"Changed posterior {job}")
    with np.load(root/"forecast.npz") as f:
        return list(manifest["jobs"]), dict(f)


def score(out, obs, jobs, forecast):
    d = Detail(training())
    y = d(obs)
    summary, refits, abundance = [], {}, []
    for i,name in enumerate(MODELS):
        p,base,pred,ll,run = draws(jobs,name)
        gain = d.log_update(obs,pred[:,:len(y)])
        est = paired(base,ll,gain)
        np.testing.assert_allclose(est.log_z[:3],forecast["z"][i],atol=1.e-8,rtol=0.)
        rep = [paired(base[run==r]+np.log(len(jobs)),ll[run==r],gain[run==r]) for r in range(len(jobs))]
        refits[name] = dict(z=est.log_z.tolist(),rep=[a.log_z.tolist() for a in rep],
                            ess=est.ess.tolist(),peak=est.peak.tolist())
        if i == 0:
            for j,case in enumerate(CASES):
                for k,gas in enumerate(GASES):
                    a,b = [quantiles(p[:,4+k],est.log_weights[:,l]) for l in (j,j+3)]
                    abundance.append((gas,case,*a,*b,b[1]-a[1]))
    for i,gas in enumerate(MODELS[1:]):
        l = np.array(refits["all"]["z"])-refits[gas]["z"]
        delta = l[3:]-l[:3]
        replicas = np.array(refits["all"]["rep"])-refits[gas]["rep"]
        change = replicas[:,3:]-replicas[:,:3]
        for j,case in enumerate(CASES):
            x = forecast["filters"][i,j]@y
            null = forecast["null_"+gas][:,j]
            wt = forecast["weight_"+gas][:,j]
            tail = wt@ndtr(null-x[0])
            # Displaced controls use the full posterior predictive distribution.
            cdf = forecast["wfull"][:,j]@ndtr(x[1:]-forecast["full"][:,i,j,1:])
            control = 2.*np.minimum(cdf,1.-cdf)
            passes = tail < ALPHA and control.min() >= .001 and delta[j]>0
            summary.append((gas,case,l[j],l[3+j],delta[j],delta[j]-delta[0],
                            np.ptp(change[:,j]),x[0]-wt@null,tail,*control,passes))
    table(out,"scores.csv","gas case lnK_B lnK_N update interaction replicate_span z null_tail p_minus8 p_plus8 passes",summary)
    table(out,"abundance.csv","gas case B16 B50 B84 N16 N50 N84 shift",abundance)
    (out/"estimates.json").write_text(json.dumps(refits,indent=2))
    diagnostics = dict(dof=len(y)-len(d.start),zero_chi=y@y,
        full_mean_chi=[np.linalg.norm(y-d(m))**2 for m in forecast["means"][0]])
    (out/"detail.json").write_text(json.dumps(diagnostics,indent=2))
