"""Test small G395H atmospheres directly, including joint gas omissions."""
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from blocks import splits,scores
from detector import response,sample
from diagnose import assess
from forecast import ROOT,read
from isotopes import load_iso
from observations import inputs,total,means,Observation
from refits import extraction
from retrieval import BASE,fit,forward,jacobian,output_metrics

# Water, carbon dioxide and sulfur dioxide are present in every model.
CASES = dict(three=(5,6,8,9),plusCO=(6,8,9),plusCH4=(5,8,9),five=(8,9))


def run():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    c = total(g,"correlated")
    y = np.load(ROOT/"score/released.npy")
    public = read("singData/public.npz")
    data = read("isoMeans/fits.npz")
    allcols = Observation(y,c,g["wave"])
    experiments = dict(all=allcols,means=means(g,c),native=Observation(y,c,g["wave"],mask=g["use"]),
                       fire=extraction(public,"sing"))
    art,_,high,predict = load_iso()
    a,b = map(jnp.asarray,response(np.asarray(art.nu_grid),g,public=(public["wave"],public["width"]),order=16))
    fire = jax.jit(lambda p,f:sample(a,b,high(p,f)))
    fn = jax.jit(predict)
    fitted,sols,blocks,rows = {},{},{},{}
    base = read("foldAll/blocks.npz")["uniform"]
    for name,off in CASES.items():
        f = data["uniform_f"].copy()
        f[np.array(off)-3] = 0.
        free = [k for k in BASE if k not in off]
        for experiment,d in experiments.items():
            key = experiment+"_"+name
            method = forward(fire if experiment=="fire" else fn,f)
            choices = []
            for tag in ("uniform","noCH4" if 6 in off else "noCO"):
                source = read("isoNative/fits.npz") if tag=="uniform" else data
                p = source[tag+"_p"].copy()
                p[3:10] = np.maximum(p[3:10],-8.)
                p[list(off)] = -12.
                choices.append(fit(d,method,p,free,name=key))
            sol = min(choices,key=lambda s:s.cost)
            sol.pack(fitted,key)
            sols[key] = sol
            report = rows[key] = dict(cost=sol.cost,status=int(sol.status),spread=abs(choices[0].cost-choices[1].cost))
            if experiment!="all":
                continue
            report["residuals"] = assess(g,d,sol,data)
            folds = []
            if name=="plusCO":
                # Inactive factors are exactly zero. Keep the two scale constraints
                # in their usual slots for the existing prediction calibration.
                fitted["uniform_p"] = sol.p
                blocks["uniform_status"] = np.zeros(5,dtype=int)
                j = np.zeros((len(y),12))
                j[:,free] = jacobian(method,sol.p,free)
                fitted["uniform_native_jac"] = j
            for k,train,test,block in splits(g,d):
                section = Observation(y,c,g["wave"],mask=train)
                part = fit(section,method,sol.p,free,name=key+"_fold"+str(k))
                if not part.status:
                    part = fit(section,method,part.p,free,name=key+"_retry"+str(k))
                assert part.status>0
                folds.append(scores(d,method,part,train,test,block))
                if name=="plusCO":
                    blocks["prediction"+str(k)] = part.y
                    blocks["uniform_status"][k] = part.status
            result = blocks[name] = np.vstack(folds)
            np.testing.assert_array_equal(result[:,0],base[:,0])
            diff = result[:,1]-base[:,1]
            report.update(gain=diff.sum(),se=diff.std(ddof=1)*np.sqrt(len(diff)))
            print(name,report["residuals"]["peak"],"gain vs seven",report["gain"],report["se"],flush=True)
        np.savez(out.with_name("fits.npz"),**fitted)
        np.savez(out.with_name("blocks.npz"),**blocks)
        out.with_name("models.json").write_text(json.dumps(rows,indent=2))
    out.write_text(json.dumps(dict(summary="Physical fits with three, four or five trace gases. Detector residuals and common-block scores for the whole G395H spectrum.",
                       metrics=output_metrics(sols))))


if __name__=="__main__":
    run()
