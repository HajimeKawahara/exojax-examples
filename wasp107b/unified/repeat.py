"""Prospective power of a common contrast for finite families of atmospheric fits."""
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import jax
import numpy as np
from orthramp import factorize
from scipy.stats import norm

from hulls import separate
from passbands import U, Sample
from solve import contamination

LEVEL = .01
TARGET = norm.isf(LEVEL)+norm.ppf(.80)


def family(names,dcost):
    rows = {}
    for label in names.split(","):
        job,key,*choice = label.split("/")
        star = int(choice[0]) if choice else 3400
        scores = json.loads((U/job/"scores.json").read_text())
        subset = {k:v for k,v in scores.items() if k.rsplit("_",1)[0]==key
                  and v["status"]>0 and v["optimality"]<=20}
        minimum = min(q["cost"] for q in subset.values())
        with np.load(U/job/"fits.npz") as archive:
            for name,row in sorted(subset.items(),key=lambda a:a[1]["cost"]):
                if row["cost"]<=minimum+dcost:
                    factor = contamination(np.asarray(row["p"]),star) if star else 1.
                    rows[job+"/"+name] = archive[name+"_y"]/factor
    return rows


@lru_cache
def view(tag,law):
    mode = tag if tag in ("means","sing","all") else "native"
    key = "G395H" if tag in ("native","means","sing","all") else tag.split("-")[0]
    law,_,cut = law.partition("-")
    omitted = {
        "SOSS-near": [(0.,1.1),(1.7,20.)],
        "G395H-NRS1": [(3.77,20.)],
        "G395H-NRS2": [(0.,3.77)],
        "G395H-three": [(0.,3.05),(3.55,20.)],
        "G395H-four": [(0.,4.52),(4.82,20.)],
        "G395H-SO2": [(0.,3.95),(4.15,20.)],
        "G395H-awaySO2": [(3.95,4.15)],
        "MIRI-SO2": [(0.,7.1),(9.1,20.)],
        "MIRI-awaySO2": [(7.1,9.1)],
        "G395H-away3": [(3.05,3.55)],
        "G395H-away4": [(4.52,4.82)],
        "MIRI-center": [(0.,5.55),(9.,20.)],
        "MIRI-blue": [(0.,5.6),(7.15,20.)],
        "MIRI-red": [(0.,7.15)],
    }
    from errors import law as noise
    covariance = (lambda k,w,s:noise(k,w,s,law)) if law in ("Edge","Transfer","Mix","Red") else None
    sample = Sample(mode=mode,cut=cut or "science",level="poly",law=law,covariance=covariance,
                    subset=[key],omit={key:omitted.get(tag,[])})
    v = sample.obs[key]
    x = sample.design[key]
    if key=="G395H":
        # Independent level and linear slope in each detector. Build before
        # compression to keep the same nuisance span in both samplings.
        w = np.load(U/"uIP/stellar.npz")["wave"][sample.ix[key]]
        x = v.observe(np.column_stack([np.ones(len(w)),w,w>3.77,(w>3.77)*w]))
        if np.all(v.wave<3.77) or np.all(v.wave>3.77):
            x = x[:,:2]
    return sample.ix[key],v,x


def project(templates,count,tag,law,colors):
    ix,v,x = view(tag,law)
    if colors:
        tab = np.load(U/"uIP/stellar.npz")
        pick = [list(tab["temp"]).index(t) for t in colors]
        star = (tab["ratios"][ix][:,pick]-1.)*templates[ix].mean(1)[:,None]
        x = np.column_stack([x,v.observe(star)])
    op = factorize(x,cholesky=v.L)
    bank = v.observe(templates[ix])
    z = np.asarray(op.apply(bank-bank[:,[count]]))
    return z,v,x,op,bank


def compare(blocks,count):
    z = np.vstack([q[0] for q in blocks])
    a,b = z[:,:count],z[:,count:]
    point = np.linalg.norm(a[:,0]-b[:,0])
    nearest = np.sqrt(np.maximum(0.,((a*a).sum(0)[:,None]+(b*b).sum(0)-2*a.T@b).min()))
    q,r = np.linalg.qr(z,mode="reduced")
    sol = separate(r[:,:count],r[:,count:],np.eye(len(r)),tol=1.e-6)
    stats = dict(n=len(z),rank=sum(int(q[3].rank) for q in blocks),point=point,nearest=nearest,
                 lower=sol.gap,upper=sol.upper,status=sol.status,
                 worst_pair_ceiling=norm.cdf(nearest-norm.isf(LEVEL)))
    if sol.weights is None:
        return stats,None
    h,variance,s = [],[],np.zeros(z.shape[1])
    cutpoints = np.cumsum([len(block[0]) for block in blocks])[:-1]
    for (_,v,x,op,bank),u in zip(blocks,np.split(q@sol.weights,cutpoints),strict=True):
        w = np.asarray(op.adjoint(u))
        np.testing.assert_allclose(w@x,0.,atol=1.e-6)
        variance.append(float(w@v.cov@w))
        s += w@bank
        h.append(w)
    np.testing.assert_allclose(sum(variance),1.,atol=1.e-7)
    stats["variance_fractions"] = variance
    h = np.concatenate(h)
    cut = s[count:].max()+norm.isf(LEVEL)
    power = norm.cdf(s[:count].min()-cut)
    np.testing.assert_allclose(s[:count].min()-s[count:].max(),sol.gap,atol=1.e-7)
    stats.update(power=power,threshold=cut,precision_factor=sol.gap/TARGET,
                 independent_visits=int(np.ceil((TARGET/sol.gap)**2)),
                 unit_noise_ppm=sol.gap/np.linalg.norm(h)/TARGET)
    return stats,h


def run(first,second,dcost="6"):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    a,b = [family(x,float(dcost)) for x in (first,second)]
    bank = np.column_stack([*a.values(),*b.values()])
    report = dict(A=list(a),B=list(b),level=LEVEL,required=TARGET,tests={})
    weights = {}
    @lru_cache
    def part(band,law,i):
        if band in ("native","means","sing") and law!="reported":
            return part(band,"reported",i)
        return project(bank,len(a),band,law,([], [3400], [3000,3400,4000,4800])[i])
    external = ("F322W2","F444W","SOSS","MIRI")
    combo = {"joint":("native",*external),"compressed":("means",*external),
             "published":("sing",*external),"two":("native","MIRI")}
    for tag in ("native","means","sing",*external,"MIRI-center","MIRI-blue","MIRI-red",*combo):
        laws = ["reported"] if tag in ("native","means","sing") else ["reported","correlated"]
        for law in laws:
            for i in range(3):
                key = f"{tag}_{law}_{i}"
                stat,h = compare([part(band,law,i) for band in combo.get(tag,(tag,))],len(a))
                report["tests"][key] = stat
                if h is not None:
                    weights[key] = h
                if i==1:
                    print(key,np.round([stat[k] for k in ("point","nearest","lower","upper")],3),flush=True)
        out.with_name("power.json").write_text(json.dumps(report))
    np.savez(out.with_name("weights.npz"),**weights)
    out.write_text(json.dumps(dict(summary="Prospective common linear contrast at size 0.01, conditional on the indicated finite spectral families. Independent Gaussian repeats.")))


if __name__=="__main__":
    run(*sys.argv[1:])
