"""Challenge the 300 microbar CS2 tests with fixed CO and isotope alternatives."""
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy.stats import norm

from challenge import U, spectra, support, view


def read(job,name="scores"):
    return json.loads((U/job/(name+".json")).read_text())


def groups():
    raw = read("uCSDeepUnionTime","choices")
    same,grad,ratio,stress = [],[],[],[]
    for k,v in read("uJointFull").items():
        if "CO-" in k:
            grad.append("uJointFull/"+k)
        else:
            j,key = ("uWeakRetry","ppb30") if "base" in k else ("uCSMethane","CS2-deep-4-300@30")
            assert abs(v["cost"]-read(j)["noiseThree-full"+key+"_"+k[-3:]]["cost"])<.01
            same.append("uJointFull/"+k)
    for k in read("uIsoProfiles"):
        if "|both@0.5_" in k or "|both@2_" in k:
            ratio.append("uIsoProfiles/"+k)
        if "|CO@16_" in k:
            stress.append("uIsoProfiles/"+k)
    assert list(map(len,(raw["A"],raw["B"],same,grad,ratio,stress)))==[11,12,6,12,12,6]
    names = raw["A"]+raw["B"]+grad+ratio+stress
    return names,{"original":23,"gradient":35,"common":47,"stress":53}


def run(job):
    out = Path(os.environ["MCEG_RESULT"])
    names,stages = groups()
    a = np.array(["CS2-deep" in k for k in names])
    choices = {k:[x for x,b in zip(names[:47],a) if b==z] for k,z in zip("AB",[True,False])}
    assert list(map(len,choices.values()))==[23,24]
    out.with_name("choices.json").write_text(json.dumps(choices))
    quiet = spectra(names)
    ratios = np.load(U/"uIP/stellar.npz")["ratios"]
    tests = read(job,"plans")["tests"]
    rows = {}
    for test,h in np.load(U/job/"weights.npz").items():
        tag,law = test.split("/")
        if tag in ("SOSS","F322W2"):
            continue
        r = tests[test]
        ix,v,x = view(tag,law)
        np.testing.assert_allclose(h@x,0.,atol=1.e-7)
        for other,sd in r["sd"].items():
            np.testing.assert_allclose(h@view(tag,other)[1].cov@h,sd**2,atol=1.e-7)
        if v.project is None:
            ix = ix[v.mask]
        else:
            h = v.project.T@h
        q = h[:,None]*quiet[ix]*np.where(a,-1.,1.)
        star = np.c_[np.ones(len(ix)),1.+.05*(ratios[ix]-1.)]
        bounds = np.array([support(y,star,star)[:2] for y in q.T])
        sd = np.array(list(r["sd"].values()))/np.sqrt(r["worst"]["n"])
        table = {}
        for name,values in (("quiet",np.tile(q.sum(0)[:,None],2)),("mixed",bounds)):
            for stage,n in stages.items():
                left,right = [np.flatnonzero(a[:n]==b) for b in (True,False)]
                low,high = -values[left].max(0),values[right].max(0)
                if name=="mixed" and n==(23 if job=="uCSDeepUnionSeparate" else 47):
                    np.testing.assert_allclose([low[1],high[1]],[r["min_A"],r["max_B"]],atol=1.e-7,rtol=0.)
                def tails(z):
                    return norm.cdf(z[:,None]/sd)
                size = [tails(high-r["cut_A"]).max(1),tails(r["cut_B"]-low).max(1)]
                power = [tails(low-r["cut_A"]).min(1),tails(r["cut_B"]-high).min(1)]
                table[name+"/"+stage] = dict(gap=low-high,size=size,power=power,
                    witness=[names[i[values[i,0].argmax()]] for i in (left,right)])
        rows[test] = table
        print(test,table["mixed/common"]["gap"],flush=True)
    out.with_name("risks.json").write_text(json.dumps(rows,default=lambda z:z.tolist(),allow_nan=False))
    out.write_text(json.dumps(dict(summary="Fixed CS2 risks under CO gradients and changes of isotope ratio. Nominal response and finite planetary examples.")))


if __name__=="__main__":
    run(*sys.argv[1:])
