"""End-to-end artificial release. Each template has a known conditional strength."""
import csv
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.special import ndtr

from detail import Detail
from forecast import ALPHA, forecasts
from likelihood import training
from posterior import MODELS
from run import digest
from score import read_forecast, score


def check(root):
    rng = np.random.default_rng(715)
    d = Detail(training())
    q, _ = np.linalg.qr(d(rng.normal(size=(5,len(d.e)))).T)
    strength = np.array([.2,1.,3.,5.,9.])
    lines = q.T*strength[:,None]*d.e
    all_g = lines.sum(0)
    # Two independent estimates for every exact discrete sum, with orthogonal gas directions.
    jobs = []
    for k in range(2):
        job = root/str(k)
        job.mkdir()
        jobs.append(str(job))
        info = {}
        for i,model in enumerate(MODELS):
            center = all_g if not i else all_g-lines[i-1]
            n = 30
            x = rng.normal(size=(n,10))
            base = np.full((n,3),-np.inf)
            base[:10,0],base[10:,1:] = -np.log(10),-np.log(20)
            file = job/f"{model}.npz"
            np.savez(file,p=x,pred=np.tile(center,(n,1)),log_base=base,ll=np.zeros((n,3)))
            info[model] = {"sha256":digest(file)}
        (job/"replay.json").write_text(json.dumps(info))
    forecasts(root,jobs)
    locked, forecast = read_forecast(root)
    for case,obs in (("line",all_g),("null",np.zeros_like(all_g))):
        out = root/case
        out.mkdir()
        score(out,obs,locked,forecast)
        rows = list(csv.DictReader((out/"scores.csv").open()))
        delta = np.array([float(r["update"]) for r in rows]).reshape(-1,3)
        expect = strength**2*(.5 if case=="line" else -.5)
        np.testing.assert_allclose(delta.T,np.tile(expect,(3,1)),atol=1.e-10,rtol=0.)
        p = [float(r["null_tail"]) for r in rows[::3]]
        np.testing.assert_allclose(p,ndtr(-strength) if case=="line" else .5,atol=1.e-10,rtol=0.)
    counts = list(csv.DictReader((root/"power.csv").open()))
    rates = np.array([[float(r[k]) for k in ("power","null_rate","recovery")] for r in counts])
    return dict(max_false_alarm_error=float(abs(rates[:,1]-ALPHA).max()),
                max_power_error=float(abs(rates[:,0]-rates[:,2]).max()),
                analytic_score_tests=2*len(rows),absolute_tolerance=1.e-10)


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        result = check(Path(tmp))
        print(result)
        if "W39_JOB" in os.environ:
            dest = Path(os.environ["W39_JOB"])
            (dest/"check.json").write_text(json.dumps(result,indent=2))
