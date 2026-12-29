"""Forecast F444W and MIRI levels after withholding both sulfur bands."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import log_ndtr, logsumexp
from scipy.stats import combine_pvalues, norm

from band_shape import training, predict, estimate, summarize, read, U
from instrument_posterior import MODES
from odds_table import supported


def levels(k,source,n,rule,shifted,planets=None):
    if planets is not None:
        rest,score,star,z = predict(k,None,n,rule,planets=planets,shifted=shifted)
    elif shifted or source.startswith("uGradient") or isinstance(rule,tuple):
        with np.load(U/source/"draws.npz") as a:
            rest,score,star,z = predict(k,None,n,rule,planets=a["y"],shifted=shifted)
    else:
        rest,score,star,z = predict(k,source,n,rule,levels=True)
    density = logsumexp(star+norm.logpdf(z),axis=1)
    tails = [logsumexp(star+log_ndtr(q),axis=1) for q in (z,-z)]
    np.testing.assert_allclose(np.logaddexp(*tails),0.,atol=1.e-9)
    return rest,score,density,np.stack(tails,axis=1)


def compare(src,n,mode,packet=None):
    ref = read(src,"reference") if packet is None else dict(labels=[v+"/joint" for v in MODES])
    extract = mode=="extract"
    controls = mode in ("errors","errorsPeak")
    shifted = mode in ("peak","errorsPeak") or extract
    gradient = src.startswith("uGradient")
    if gradient:
        assert ref["model"] in ("deep","upper")
    elif not shifted and packet is None:
        tag = "OmitAligned" if "Bare" in src else "CSAligned"
        previous = read("uShapeSampling"+(tag if controls else mode),"shapes")[src]
    planets = None
    if packet is not None:
        assert mode in ("base","peak")
        planets,pi,lw = packet
    else:
        with np.load(U/src/"draws.npz") as a:
            pi = a["pi"][a["take"]]
            lw = training(src,n,ref,a["lw"])
    def band(k,rule):
        choice = rule
        if controls and rule!="Three":
            from passbands import Sample
            from visit_errors import alternative
            obs = Sample(subset=[k],level="none",cut="full",
                         covariance=lambda key,x,s:alternative(key,x,s,rule))
            choice = obs,rule
        r,s,d,t = levels(k,src,n,choice,shifted,planets)
        if controls:
            state = "uErr"+("Omit" if "Bare" in src else "CS")
            old = read(state,"integrals")[src]["values"]
            j = ref["labels"].index("full/drop"+k)
            for tag,ll in [("whole",r+s),*([("rest",r)] if not shifted else [])]:
                total = ref["log_z"][j]+logsumexp(lw[:,j]+ll)
                np.testing.assert_allclose(total,old[k+"/"+rule+"/"+tag][0],rtol=0.,atol=1.e-5)
        if extract:
            state = "uInstPred"+src.removeprefix("uInst").removesuffix("Ref")
            old = read(state,"integrals")[src]["values"]
            j = ref["labels"].index("full/drop"+k)
            total = ref["log_z"][j]+logsumexp(lw[:,j]+r+s)
            expected = old["full/"+rule+"/"+k+"/whole"][0]
            np.testing.assert_allclose(total,expected,rtol=0.,atol=1.e-5)
        return r,s,d,t
    camera = band("F444W","Three")
    infrared = band("MIRI","Three")
    original = infrared[0]+infrared[1]
    result = {}
    rules = ["Three","Transfer"]
    if controls:
        from visit_errors import RULES
        rules = ["Three",*RULES]
    if extract:
        rules += ["Eureka","CASCADe","TEATRO","Pegasus","tshirt"]
    for rule in rules:
        swap = rule in ("Pegasus","tshirt","CameraTransfer")
        fr,fs,fd,ft = band("F444W",rule) if swap else camera
        mr,ms,md,mt = infrared if swap or rule=="Three" else band("MIRI",rule)
        for v in MODES if rule=="Three" and not (extract or controls) else ["full"]:
            j = ref["labels"].index("CO/"+v if gradient else v+"/joint")
            both = lw[:,j]-camera[1]-original+mr
            if swap:
                both = both+fr-camera[0]
            # Both levels hidden, or restore only one level, in either order.
            terms = np.column_stack([np.zeros(len(pi)),ft,mt,fd,fd[:,None]+mt,
                                     md,md[:,None]+ft])
            mass,cov = estimate((both+np.log(pi))[:,None]+terms,pi)
            t = summarize(mass)
            table = np.column_stack([t.log_z,t.ess,t.peak,np.sqrt(cov.diagonal())])
            # Restore each whole band to recover the single-band prediction.
            if rule=="Three":
                for k,ll,tails in (("F444W",ms,ft),("MIRI",fs,mt)):
                    trained = both+ll
                    cdf = np.exp(logsumexp(trained+tails[:,0])-logsumexp(trained))
                    if packet is None and not (gradient or shifted):
                        expected = previous[v+"/"+k]["test"]["axis_cdf"]
                        np.testing.assert_allclose(cdf,expected,rtol=0.,atol=1.e-6)
                np.testing.assert_allclose(logsumexp(both+fs+ms),0.,atol=1.e-7)
            for order,idx in (("F444W",[0,1,2,5,6,7]),("MIRI",[8,9,10,0,3,4])):
                a,b = np.exp(t.log_z[idx].reshape(2,3)[:,1:]-t.log_z[idx[::3],None])
                np.testing.assert_allclose([a.sum(),b.sum()],1.,atol=1.e-8,rtol=0.)
                scores = []
                for p in b:
                    z = combine_pvalues([a[1],p],method="stouffer").statistic
                    scores.extend([z,2*norm.sf(abs(z))])
                np.testing.assert_allclose(scores[::2],np.array([
                    norm.ppf(a[0])-norm.ppf(b[0]),norm.ppf(a[0])+norm.ppf(b[0])
                ])/np.sqrt(2.),atol=1.e-8,rtol=0.)
                result[v+"/"+rule+"/"+order] = dict(
                    estimates=[a[0],b[0],*scores],supported=all(supported(r) for r in table[idx]),
                    terms=table[idx].tolist())
    return result


def run(mode,*sources):
    out = Path(os.environ["MCEG_RESULT"])
    result = {}
    for src in sources:
        lo,hi = [compare(src,n,mode) for n in (96,192)]
        for key,x in hi.items():
            assert lo[key]["supported"]==x["supported"]
            x["gap"] = max(abs(np.array(x["estimates"])-lo[key]["estimates"]))
            assert x["gap"]<1.e-5
            print(src,key,x["supported"],np.round(x["estimates"],6),flush=True)
        result[src] = hi
        out.with_name("two.json").write_text(json.dumps(result,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Conditional F444W and MIRI level tests in both orders. Check the sign, support, model changes and selection of the bands.")))


if __name__=="__main__":
    run(*sys.argv[1:])
