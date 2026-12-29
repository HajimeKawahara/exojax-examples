"""Stellar quadrature control on the retained weak methane and CO profile samples."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from band_forecast import estimate, summarize, selected, visit
from odds_table import read, supported, U


def correct(src):
    r = read(src,"reference")
    with np.load(U/src/"draws.npz") as a:
        pi = a["pi"][a["take"]]
        y,ll,lw = a["y"],a["ll"],a["lw"]
    labels = r["labels"]
    old = np.column_stack([r[k] for k in ("log_z","ess","peak","error")])
    if src.startswith("uGradient"):
        from co_predict import likelihoods
        new = likelihoods(y,192)
        data = read(src.replace("Gradient","Grad").removesuffix("Ref"),"integrals")["values"]
    else:
        terms = {}
        def one(v,k):
            s = selected("Three-"+v)
            return visit(y,s.ix[k],s.obs[k],order=192)[0]
        common = one("full","SOSS")+one("full","F322W2")
        f,m = one("full","F444W"),one("full","MIRI")
        for v in ("full","native","means","sing"):
            base = common+one(v,"G395H")
            terms[v+"/joint"] = base+f+m
            terms[v+"/dropF444W"] = base+m
            terms[v+"/dropMIRI"] = base+f
        new = np.column_stack([terms[k] for k in labels])
        group = src.replace("uInst","uInstPred").removesuffix("Ref")
        data = read(group,"integrals")[src]["values"]
    expected = np.array([data[k] for k in labels])
    offset = lw[:,0]+old[0,0]-ll[:,0]+np.log(pi)
    for columns,ref in ((ll,old),(new,expected)):
        mass,cov = estimate(columns+offset[:,None],pi)
        t = summarize(mass)
        table = np.column_stack([t.log_z,t.ess,t.peak,np.sqrt(cov.diagonal())])
        np.testing.assert_allclose(table,ref,atol=1.e-6,rtol=1.e-7)
        np.testing.assert_allclose(table[:,0],ref[:,0],atol=1.e-6,rtol=0.)
    assert [supported(x) for x in table]==[supported(x) for x in old]
    diff = abs(old-table).max(0)
    assert diff[0]<1.e-5
    return t.log_weights,dict(labels=labels,table=table.tolist(),changes=diff.tolist(),
                              weight_l1=np.sum(abs(np.exp(t.log_weights)-np.exp(lw)),axis=0).tolist())


def run(*sources):
    out = Path(os.environ["MCEG_RESULT"])
    weights,checks = {},{}
    for src in sources:
        weights[src],checks[src] = correct(src)
        print(src,checks[src]["changes"],max(checks[src]["weight_l1"]),flush=True)
    np.savez(out.with_name("weights.npz"),**weights)
    out.with_name("checks.json").write_text(json.dumps(checks,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Stellar integration at 192 nodes for every training likelihood, using the original retained planets and selection probabilities.")))


if __name__=="__main__":
    run(*sys.argv[1:])
