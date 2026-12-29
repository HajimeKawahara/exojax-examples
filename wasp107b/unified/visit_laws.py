"""Evaluate frozen four-visit fits under the noise laws of the joint analysis."""
import json
import os
from pathlib import Path

import numpy as np

from band_forecast import visit
from errors import selected
from observations import Observation
from passbands import U, VISITS, WINDOWS


def forecasts(k):
    predictions,meta = [],{}
    for job,tag in (("uExcluded2",k+"T3400"),("uSOexclude","omit"+k+"plain+loss285"),
                    ("uCSexclude","omit"+k+"CS2+loss285")):
        scores = json.loads((U/job/"scores.json").read_text())
        with np.load(U/job/"fits.npz") as f:
            key = str(f[tag+"_best"])
            for label,row in scores.items():
                if label.rsplit("_",1)[0]!=tag:
                    continue
                assert set(row["chi"])==set(VISITS)-{k}
                assert row["p"][15+VISITS.index(k)]==0.
                assert row["status"]>0 and row["optimality"]<20.
                t = int(row["p"][1])
                assert label==tag+"_"+str(t)
                predictions.append(f[label+"_y"])
                meta[job+"/"+str(t)] = dict(dq=row["cost"]-scores[key]["cost"],
                                             best=key==label,score={})
    return np.stack(predictions),meta


def run():
    out = Path(os.environ["MCEG_RESULT"])
    results = {}
    for k in VISITS[1:]:
        y,meta = forecasts(k)
        windows = WINDOWS[k]+([(4.52,4.82)] if k=="F444W" else [])
        err = 0.
        for law in ("Quoted","Edge","Mix","Transfer"):
            for suffix in ("","-full") if k=="MIRI" else ("",):
                obs = selected(law+suffix)
                v = obs.obs[k]
                ix = obs.ix[k][v.mask]
                np.testing.assert_allclose(obs.wave[obs.rows[k]],v.wave)
                def lp(mask,order):
                    m = Observation(v.data,v.cov,v.wave,mask=mask)
                    q = visit(y,ix,m,order=order)[0]
                    return q-.5*(m.logdet+len(m.data)*np.log(2.*np.pi))
                masks = {"joint":np.ones(len(ix),bool)}
                for a,b in windows:
                    masks[str(a)] = (v.wave<a)|(v.wave>b)
                    assert not masks[str(a)].all()
                for label,mask in masks.items():
                    q = lp(mask,192)
                    err = max(err,float(np.max(abs(q-lp(mask,96)))))
                    if label=="joint":
                        full = q
                    else:
                        q = full-q
                    for s,r in zip(q,meta.values(),strict=True):
                        r["score"].setdefault(law+suffix,{})[label] = s
        print(k,"maximum order difference",err,flush=True)
        results[k] = dict(rows=meta,error=err)
        out.with_name("visits.json").write_text(json.dumps(results))
    out.write_text(json.dumps(dict(summary="Four-visit point forecasts. Joint and conditional log densities for the omitted visit with error laws fixed in advance of scoring.")))


if __name__=="__main__":
    run()
