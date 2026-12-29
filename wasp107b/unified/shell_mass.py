"""Check reference posterior mass at large hypothetical guide weights."""
import csv
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from odds_table import read, supported
from shells import restore, U
from trial import digest

assert digest(U/"depot/methods/proposal_coverage/coverage_check.py")=="2a54bbc16d85e9b75e91c345647298857b96255afaefcfc463ef4e6961a0fbaa"
sys.path.insert(0,str(U/"depot"))
from methods.proposal_coverage.coverage_check import compare


def band_terms():
    import jax
    from marginal import LABELS, DELETED, likelihood
    labels = LABELS+DELETED
    views = [r+"-native" for r in ("Edge","Transfer")]+DELETED
    return views,labels,jax.jit(jax.vmap(likelihood(96,svd=True,windows=True)))


def band_masses(src,ref,a,views,labels,terms):
    from reference import estimate, summarize
    y = a["y"]
    ll = np.vstack([np.asarray(terms(y[i:i+16])) for i in range(0,len(y),16)])
    for j,k in enumerate(ref["labels"]):
        if k in labels:
            np.testing.assert_allclose(ll[:,labels.index(k)],a["ll"][:,j],rtol=0.,atol=1.e-6)
    ix = ref["labels"].index("Edge-native")
    volume = a["lw"][:,ix]+ref["log_z"][ix]-a["ll"][:,ix]
    pi = a["pi"][a["take"]]
    ll = ll[:,[labels.index(k) for k in views]]
    m,v = estimate(ll+(volume+np.log(pi))[:,None],pi)
    t = summarize(m)
    table = np.stack([t.log_z,t.ess,t.peak,np.sqrt(np.diag(v))],axis=1)
    forecast = {} if src.startswith("uCommon") else read(src[:-3]+"Forecast","predictions")
    for k,row in zip(views,table):
        if k in ref["labels"]:
            j = ref["labels"].index(k)
            old = [ref[field][j] for field in ("log_z","ess","peak","error")]
        elif k in forecast:
            r = forecast[k]
            old = [r["log_train"],r["ess"][1],r["peak"][1],r["selection_sd"][1]]
        else:
            continue
        np.testing.assert_allclose(row[0],old[0],rtol=0.,atol=1.e-6)
        np.testing.assert_allclose(row,old,rtol=1.e-6,atol=1.e-7)
    return table,ll,t.log_weights


def run(*refs,bands=False,all_views=False):
    out = Path(os.environ["MCEG_RESULT"])
    views = ["Edge-native","Edge-means","Edge-sing"]
    if all_views:
        views = read(refs[0],"reference")["labels"]
        assert all(read(s,"reference")["labels"]==views for s in refs)
    if bands:
        views,labels,terms = band_terms()
    totals = []
    donors = {}
    models,seeds = set(),set()
    for src in refs:
        ref = read(src,"reference")
        job = ref["source"]
        info = read(job,"stats")
        assert info["grid"]=="Guide" and info["done"] and info["usable"]
        assert info["labels"]==ref["labels"] and info["model"]==ref["model"]
        models.add(ref["model"])
        seeds.add(info["seed"])
        with np.load(U/src/"draws.npz") as a, np.load(U/job/"posterior.npz") as b:
            take = a["take"]
            np.testing.assert_array_equal(a["p"],b["p"][take])
            if bands:
                table,ll,w = band_masses(src,ref,a,views,labels,terms)
                totals.extend((src,k,*r,supported(r)) for k,r in zip(views,table))
                print(src,"weights checked",flush=True)
            else:
                ix = [ref["labels"].index(s) for s in views]
                table = np.stack([np.asarray(ref[k])[ix] for k in ("log_z","ess","peak","error")],axis=1)
                ll,w = (a[k][:,ix] for k in ("ll","lw"))
            ok = list(map(supported,table))
            donors[src] = (job,info,table[:,0],ok,b["u"][take],ll,w,np.log(a["pi"][take]))
    assert len(seeds)==len(refs) and len(models)==1
    rows = []
    for target,(job,info,z,good,*_) in donors.items():
        with tempfile.TemporaryDirectory() as folder:
            s = restore(job,info,folder).sampler
        for source,(_,_,norm,ok,points,ll,lw,logpi) in donors.items():
            shell = s.shell_association(points)
            assert min(shell)>=0
            density = np.log(s.shell_n[shell])-s.shell_log_v[shell]
            weight = ll-density[:,None]-z
            if target==source:
                np.testing.assert_allclose(weight-logpi[:,None],lw,rtol=0.,atol=1.e-7)
                assert np.all(np.exp(weight[:,good])<.1)
                continue
            volume = lw+norm-ll
            np.testing.assert_allclose(volume,volume[:,[0]]*np.ones_like(volume),rtol=0.,atol=1.e-7)
            for j,view in enumerate(views):
                for cut in (.1,1.):
                    keep = weight[:,j]>np.log(cut)
                    val = compare(volume[:,j],ll[:,j],density,z[j],cut)
                    gap = norm[j]-z[j]
                    np.testing.assert_allclose(val.mass_fraction,np.exp(lw[keep,j]).sum(),atol=1.e-10)
                    np.testing.assert_allclose(val.mass_fraction+np.exp(val.log_outside_ratio-gap),1.,atol=1.e-10)
                    assert val.expected_draws<=(val.mass_fraction*np.exp(gap)/cut)+1.e-8
                    rows.append(dict(target=target,source=source,view=view,cut=cut,
                        target_ok=bool(good[j]),source_ok=bool(ok[j]),
                        n=int(keep.sum()),mass=val.mass_fraction,ess=val.mass_ess,
                        max_log_weight=weight[:,j].max(),expected=val.expected_draws,
                        count_ess=val.draws_ess,gap=gap,outside=val.log_outside_ratio))
        print(target,good,flush=True)
    with out.with_name("regions.csv").open("w") as f:
        t = csv.DictWriter(f,fieldnames=rows[0].keys())
        t.writeheader()
        t.writerows(rows)
    if bands:
        with out.with_name("integrals.csv").open("w") as f:
            wr = csv.writer(f)
            wr.writerow(["source","view","log_z","ess","peak","sd","supported"])
            wr.writerows(totals)
    out.write_text(json.dumps(dict(summary="Reference posterior in regions of weak guide coverage. No changes to weights.")))


if __name__=="__main__":
    bands = sys.argv[1]=="bands"
    all_views = sys.argv[1]=="all"
    run(*sys.argv[1+(bands or all_views):],bands=bands,all_views=all_views)
