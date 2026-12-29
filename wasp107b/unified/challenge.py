"""Check the fixed repeat contrasts against changing stars and covariance."""
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy.stats import norm

from hulls import support
from pairs import sample, SIZE, power, required
from passbands import U, VISITS
from repeat import view
from solve import contamination


def spectra(names):
    columns = []
    for name in names:
        job,key = name.split("/")
        p = np.array(json.loads((U/job/"scores.json").read_text())[key]["p"])
        with np.load(U/job/"fits.npz") as f:
            columns.append(f[key+"_y"]/contamination(p,3400))
    return np.column_stack(columns)


def check(key,record,weights,bank,split,star,rng):
    mode,law,rho = key.split("_")
    labels = [mode,*VISITS[1:]]
    alternatives = ["Mix-full","Transfer-full"] if law.endswith("-full") else ["reported","Edge","Transfer"]
    cap = {"quiet":[], "cool":[3400],"mixed":list(star["temp"])}
    signs = np.where(np.arange(bank.shape[1])<split,-1.,1.)
    stats = {k:np.zeros((len(signs),2)) for k in cap}
    n = np.array(record["plan"])
    var = np.zeros((len(alternatives),len(n)))
    for i,tag in enumerate(labels):
        h = weights[key+"_"+tag]
        if not n[i]:
            assert not np.any(h)
            continue
        ix,v,x = view(tag,law)
        np.testing.assert_allclose(h@x,0.,atol=1.e-6)
        for j,other in enumerate(alternatives):
            _,w,_ = view(tag,other)
            var[j,i] = h@w.cov@h
        if v.project is None:
            ix = ix[v.mask]
        else:
            h = v.project.T@h
        q = h[:,None]*bank[ix]*signs
        stats["quiet"] += q.sum(0)[:,None]
        for name in ("cool","mixed"):
            use = np.isin(star["temp"],cap[name])
            vertices = np.c_[np.ones(len(ix)),1.+.05*(star["ratios"][ix][:,use]-1.)]
            stats[name] += np.array([support(c,vertices,vertices)[:2] for c in q.T])
    # Use an upper variance for each independent block.
    def variance(r):
        return var@(r+(1.-r)/np.maximum(n,1))
    sd = np.sqrt(variance(float(rho)))
    np.testing.assert_allclose(sd[alternatives.index(law)],1.,atol=1.e-6)
    terms = {}
    for name,data in stats.items():
        a,b = data[:split].max(0),data[split:].max(0)
        attainable,lower = -a-b
        if name=="quiet":
            np.testing.assert_allclose(lower,record["gap"],atol=1.e-6)
        assert lower<=attainable+1.e-7
        worst = np.sqrt(var.max(0)@(float(rho)+(1.-float(rho))/np.maximum(n,1)))
        terms[name] = dict(lower_gap=lower,witness_gap=attainable,upper_B=b[1],lower_A=-a[1],
              own_law_power=power(lower),worst_law_power=power(lower/worst) if lower>=0 else 0.,
              joint_sd=worst,threshold=b[1]+norm.isf(SIZE)*worst)
    sims = sample(record["gap"],SIZE,250000,rng)
    return dict(plan=record["plan"],laws=alternatives,variance=var.tolist(),
            sd=sd.tolist(),limits=terms,nominal=sims)


def run(*sources):
    out = Path(os.environ["MCEG_RESULT"])
    rng = np.random.default_rng(4610103)
    star = dict(np.load(U/"uIP/stellar.npz"))
    result = {}
    for source in sources:
        rows = json.loads((U/source/"choices.json").read_text())
        assert list(VISITS)==rows["visits"] and rows["level"]==SIZE
        np.testing.assert_allclose(required(size=SIZE),rows["required"])
        bank = spectra(rows["A"]+rows["B"])
        f = dict(np.load(U/source/"weights.npz"))
        result[source] = {}
        for key,row in rows["tests"].items():
            if "plan" not in row:
                continue
            ans = check(key,row,f,bank,len(rows["A"]),star,rng)
            result[source][key] = ans
            print(source,key,row["plan"],np.round([q["lower_gap"] for q in ans["limits"].values()],3),flush=True)
        out.with_name("limits.json").write_text(json.dumps(result))
    out.write_text(json.dumps(dict(summary="Test the same fixed repeat contrasts against independently mixed chord and disk, changing noise by instrument. Bounds condition on the supplied planet list.")))


if __name__=="__main__":
    run(*sys.argv[1:])
