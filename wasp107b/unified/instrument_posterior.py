"""Score two instruments under the low-methane models on the five released visits."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from band_forecast import estimate, selected, summarize, visit
from errors import law as noise
from observations import Observation
from passbands import Sample
from odds_table import compare, read, supported, U

BANDS = {"F444W":(4.52,4.82),"MIRI":(6.30,6.85)}
MODES = ("full","native","means","sing")
RULES = ("Three","Transfer")
OTHER = {"F444W":("short","Pegasus","tshirt"),"MIRI":("short","Eureka","CASCADe","TEATRO")}


def predict(s,k,order,y,short=False):
    v = s.obs[k]
    lo,hi = BANDS[k]
    window = (lo<=v.wave)&(v.wave<=hi)
    assert v.mask.all() and window.sum()==(20 if k=="F444W" else 3)
    whole = np.arange(len(v.wave))<(72 if k=="F444W" else 46) if short else v.mask
    assert whole[window].all()
    for tag,keep in (("whole",whole),("alone",window),("rest",whole&~window)):
        obs = Observation(v.data,v.cov,v.wave,mask=keep)
        raw = visit(y,s.ix[k],obs,order=order)[0]
        yield tag,raw,raw-.5*(obs.logdet+len(obs.data)*np.log(2*np.pi))


def measured(y,order,training=True):
    """Use proper Gaussian constants for the predicted instrument only."""
    parts = {}
    for rule in RULES:
        s = selected(rule+"-full")
        for k in BANDS:
            for tag,raw,norm in predict(s,k,order,y):
                if rule=="Three" and tag=="whole":
                    parts[k] = raw
                parts[rule+"/"+k+"/"+tag] = norm
    if not training:
        return parts
    s = selected("Three-full")
    shared = sum(visit(y,s.ix[k],s.obs[k],order=order)[0] for k in ("F322W2","SOSS"))
    rows = {}
    for view in MODES:
        z = selected("Three-"+view)
        a = shared+visit(y,z.ix["G395H"],z.obs["G395H"],order=order)[0]
        rows[view+"/joint"] = a+parts["F444W"]+parts["MIRI"]
        for k in BANDS:
            r = view+"/drop"+k
            rows[r] = a+parts["MIRI" if k=="F444W" else "F444W"]
            for law in RULES:
                for tag in ("whole","alone","rest"):
                    key = law+"/"+k+"/"+tag
                    rows[view+"/"+key] = rows[r]+parts[key]
    for k,names in OTHER.items():
        for name in names:
            extra = {} if name=="short" else {"miri" if k=="MIRI" else "camera":name}
            alt = Sample(subset=[k],cut="full",level="none",**extra,
                         covariance=lambda k,w,s:noise(k,w,s,"Three"))
            for tag,_,norm in predict(alt,k,order,y,name=="short"):
                if tag=="alone" and name=="short":
                    np.testing.assert_allclose(norm,parts["Three/"+k+"/alone"],atol=1.e-8,rtol=0.)
                rows["full/"+name+"/"+k+"/"+tag] = rows["full/drop"+k]+norm
    # Reuse the same reference draws for three deletions at full coverage.
    from band_forecast import check
    for cut,n in (("priorfull",24),("fourfull",440),("sixfull",3)):
        sub = selected("Three-"+cut)
        changed = [k for k,v in sub.obs.items() if not v.mask.all()]
        assert sum((~sub.obs[k].mask).sum() for k in changed)==n
        norm = sum(check(y,s,sub,k) for k in changed)
        drop = sum(visit(y,sub.ix[k],sub.obs[k],order=order)[0] for k in changed)
        kept = shared+parts["MIRI"] if n==440 else (
            rows["full/dropMIRI"] if n==3 else rows["full/joint"]-shared-parts["MIRI"]-parts["F444W"])
        prefix = "full/Three/"+cut+"/"
        if n==3:
            value = rows["full/Three/MIRI/whole"]-rows["full/Three/MIRI/rest"]
            np.testing.assert_allclose(rows["full/joint"]+norm-(kept+drop),value,atol=1.e-7,rtol=0.)
        else:
            rows[prefix+"whole"] = rows["full/joint"]+norm
            rows[prefix+"rest"] = kept+drop
    return rows


def paths():
    for cut in ("priorfull","fourfull"):
        prefix = "full/Three/"+cut+"/"
        yield prefix+"whole",prefix+"rest"
    for v in MODES:
        for k in BANDS:
            for law in RULES+(OTHER[k] if v=="full" else ()):
                name = "/".join((v,law,k,""))
                base = v+"/drop"+k
                yield name+"whole",base
                yield name+"alone",base
                yield name+"whole",name+"rest"


def one(src):
    from marginal import FIFTH
    r = read(src,"reference")
    assert r["labels"]==FIFTH and read(r["source"],"stats")["done"]
    with np.load(U/src/"draws.npz") as a:
        pi = a["pi"][a["take"]]
        y = a["y"]
        ll = a["ll"]
        offset = a["lw"][:,0]+r["log_z"][0]-ll[:,0]+np.log(pi)
        np.testing.assert_allclose(a["p"][:,6],np.log10(3.e-8))
        assert np.all((a["p"][:,22]==-30.)==(r["model"]=="weakBare"))
    out = dict(model=r["model"],n=len(y),errors={})
    base = None
    for order in (96,192,384):
        rows = measured(y,order)
        keys = list(rows)
        if order==96:
            diff = np.max(abs(ll-np.stack([rows[k] for k in FIFTH],axis=1)))
            assert diff<1.e-6,diff
            out["reproduction"] = diff
            from marginal import direct
            ids = ("priorfull","fourfull")
            old = direct(y[0],order,["Three-"+k for k in ids])
            trial = [rows["full/Three/"+k+"/rest"][0] for k in ids]
            out["masked"] = abs(old-trial).max()
            assert out["masked"]<1.e-6
        mass,cov = estimate(offset[:,None]+np.stack(list(rows.values()),axis=1),pi)
        t = summarize(mass)
        z = np.stack((t.log_z,t.ess,t.peak,np.sqrt(cov.diagonal())),axis=1)
        keep = [supported(v) for v in z]
        if order==96:
            old = np.stack([r[k] for k in ("log_z","ess","peak","error")],axis=1)
            np.testing.assert_allclose(z[[keys.index(k) for k in FIFTH]],old,atol=1.e-6,rtol=1.e-7)
        else:
            delta = abs(z[:,0]-base[:,0]).max()
            out["errors"][order] = [delta,flags==keep]
            if delta<1.e-5 and flags==keep:
                break
        base,flags = z,keep
    else:
        raise ValueError((src,out["errors"]))
    print(src,len(y),out["errors"],sum(keep),len(z),flush=True)
    out["values"] = dict(zip(keys,z.tolist()))
    return out


def run(*sources):
    dest = Path(os.environ["MCEG_RESULT"])
    rows = {}
    for src in sources:
        rows[src] = one(src)
        dest.with_name("integrals.json").write_text(json.dumps(rows,allow_nan=False))
    dest.write_text(json.dumps(dict(summary="Integrated F444W and MIRI likelihoods and two band forecasts. Use supported endpoints only.")))


def report(*groups):
    dest = Path(os.environ["MCEG_RESULT"])
    arms = {"weak":{},"weakBare":{}}
    for name in groups:
        for src,r in read(name,"integrals").items():
            assert src not in arms[r["model"]]
            arms[r["model"]][src] = r["values"]
    assert all(len(a)==2 for a in arms.values())
    increments = [("native/"+v,"means/"+v) for v in ("joint","dropF444W","dropMIRI")]
    table = list(compare(*arms.values(),list(paths())+increments))
    for r in table:
        for model,side in zip(arms,("full","omission")):
            sample = arms[model]
            values = [sample[src][r["view"]][0]-sample[src][r["relative_to"]][0]
                      for src in r[side].split()]
            r[model] = " ".join(map(str,values))
            r[model+"_stable"] = len(values)>1 and np.ptp(values)<.5
    with dest.with_name("scores.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    dest.write_text(json.dumps(dict(summary="Compare low methane with and without CS2 across all supported seed pairs. Positive log predictive changes favor CS2.")))


if __name__=="__main__":
    if sys.argv[1]=="report":
        report(*sys.argv[2:])
    else:
        run(*sys.argv[1:])
