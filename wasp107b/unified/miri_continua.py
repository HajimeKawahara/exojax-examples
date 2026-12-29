"""MIRI band shapes after subtracting planets trained on the other visits."""
import csv
import json
import os
from pathlib import Path

import numpy as np
from orthramp import factorize
from scipy.stats import f

from passbands import U, Sample
from solve import contamination


def costs(x,y,s):
    a = np.vander(x-x.mean(),3)
    assert np.linalg.matrix_rank(a)==3 and len(x)>3
    z = np.asarray(factorize(a,s).apply(y))
    q = np.sum(z*z,axis=0)
    np.testing.assert_allclose(q,np.linalg.lstsq(a/s[:,None],y/s[:,None],rcond=None)[1],
                               atol=1.e-7,rtol=0.)
    return q


def cases():
    train = U/"uLeaveMIRI"
    meta = json.loads((train/"scores.json").read_text())
    chosen = json.loads((U/"uMiriScale384"/"levels.json").read_text())["chosen"]
    assert len(meta)==20 and len(chosen)==4
    states = []
    with np.load(train/"fits.npz") as d:
        for k,r in meta.items():
            assert "MIRI" not in r["chi"] and 19 not in r["free"]
            p = np.array(r["p"])
            quiet = d[k+"_y"]/contamination(p,3400)
            for t in (-.05,0.,.05):
                p[19] = t
                states.append((k,t,quiet*contamination(p,3400)))

    for product in ("primary","Eureka","CASCADe","TEATRO"):
        obs = Sample(subset=["MIRI"],cut="full",miri="" if product=="primary" else product)
        s = np.sqrt(obs.obs["MIRI"].cov.diagonal())
        x = obs.wave
        y = np.column_stack([obs.data-obs.observe(v) for _,_,v in states])
        a,b = (x>=6.)&(x<8.),(x>=8.)&(x<=10.)
        dip = (x>=7.26)&(x<=7.38)
        level = (x>=6.4)&(x<=6.72)
        assert dip.sum()==1 and level.sum()==3 and b.sum()==13
        print(product,a.sum(),b.sum(),x[level],x[dip],flush=True)
        for drop,mask in (("none",a),("dip",a&~dip),("level",a&~level),("both",a&~level&~dip)):
            high,low = b.sum()-3,mask.sum()-3
            ratios = {}
            for rule,std in (("quoted",s),("Three",s*np.sqrt(2.)),
                         ("MIRIBand",s*np.where(b,1.,np.sqrt(2.))),("MIRIFlat",np.hypot(s,80.))):
                l,h = [costs(x[m],y[m],std[m]) for m in (mask,b)]
                ratio = (h/high)/(l/low)
                ratios[rule] = ratio
                if rule=="quoted":
                    continue
                if rule!="MIRIFlat":
                    mult = 2. if rule=="MIRIBand" else 1.
                    np.testing.assert_allclose(ratio,ratios["quoted"]*mult,atol=1.e-9,rtol=0.)
                tail = f.cdf(ratio,high,low)
                for i,(k,t,_) in enumerate(states):
                    yield dict(product=product,drop=drop,law=rule,fit=k,training_best=k in chosen,
                             activity=t,df_short=low,df_long=high,short=l[i],long=h[i],
                             ratio=ratio[i],lower=tail[i])


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    rows = list(cases())
    assert len(rows)==2880
    with out.with_name("comparison.csv").open("w",newline="") as stream:
        w = csv.DictWriter(stream,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out.write_text(json.dumps(dict(summary="MIRI dispersion after subtracting 20 forecasts from other wavelengths. Repeat with four reductions and three stellar settings. Descriptive checks on spent data.")))
