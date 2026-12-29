"""Power of a standard two-band F test on independent new MIRI differences."""
import json
import os
from pathlib import Path

import numpy as np
from orthramp import factorize
from scipy.linalg import helmert
from scipy.stats import beta, f

from errors import selected
from passbands import Sample

MENU = (2,3,4,5,6,8,10,12,15,20,25,30,40,50,75,100,150,200,300,500)
BANDS = {"adjacent":((6.,8.),(8.,10.)), "short":((5.,8.),(10.5,12.)),
         "full":((5.,8.),(10.5,14.))}
COV = {k:selected(k+"-full").obs["MIRI"].cov for k in ("Three","MIRIFlat","MIRIBand")}
OBS = Sample(cut="full",subset=["MIRI"]).obs["MIRI"]
SIGMA = np.sqrt(OBS.cov.diagonal())
ERRORS = {"Three":np.sqrt(2.)*SIGMA,"MIRIFlat":np.hypot(SIGMA,80.),
          "MIRIBand":np.where((OBS.wave>=8.)&(OBS.wave<=10.),1.,np.sqrt(2.))*SIGMA}


def band(null,other,lo,hi):
    mask = (OBS.wave>=lo)&(OBS.wave<hi)
    x = OBS.wave[mask]
    poly = np.vander(x-x.mean(),3)
    op = factorize(poly,ERRORS[null][mask])
    a = np.asarray(op.apply(np.eye(len(x))))
    np.testing.assert_allclose(a@poly,0.,atol=1.e-12)
    for name in (null,other):
        cov = COV[name][mask][:,mask]
        sig = ERRORS[name][mask]
        b = a*sig
        np.testing.assert_allclose(a@cov@a.T,b@b.T,atol=1.e-10,rtol=0.)
        weights = np.linalg.eigvalsh(b@b.T)
        np.testing.assert_allclose(weights[:3],0.,atol=1.e-10)
        if name==null:
            np.testing.assert_allclose(weights[3:],1.,atol=1.e-10)
    # Remove an arbitrary common spectrum in time and check the sums
    # for four visits against the actual residual matrix in one band.
    rng = np.random.default_rng(4159)
    y = rng.normal(size=(len(x),4))*sig[:,None]+rng.normal(size=(len(x),1))*200.
    v = a@y
    np.testing.assert_allclose(np.sum((v@helmert(4).T)**2),
                               np.sum((v-v.mean(axis=1,keepdims=True))**2))
    return weights[3:]


def compare(name,null,alt,rng):
    low,high = [band(null,alt,*w) for w in BANDS[name]]
    small = null=="Three"
    assert (high.mean()<low.mean())==small
    result = {}
    # Simultaneous Clopper-Pearson bounds for both possible simulation sizes.
    tail = .01/(2*2*8*len(MENU))
    for visits in MENU:
        n = visits-1
        dh,dl = len(high)*n,len(low)*n
        limit = f.ppf(.01 if small else .99,dh,dl)
        def sample(size):
            # Each residual direction contributes one chi square across
            # the n orthogonal time differences. Bands have disjoint noise.
            h = rng.chisquare(n,(size,len(high)))@high/dh
            l = rng.chisquare(n,(size,len(low)))@low/dl
            return np.count_nonzero(h/l<limit if small else h/l>limit)
        draws = 50000
        count = sample(draws)
        if .74<count/draws<.86:
            count += sum(sample(draws) for _ in range(19))
            draws *= 20
        lb = beta.ppf(tail,count,draws-count+1) if count else 0.
        ub = beta.isf(tail,count+1,draws-count) if count<draws else 1.
        p = dict(threshold=limit,draws=draws,power=count/draws,lower=lb,upper=ub)
        if "MIRIBand" in (null,alt):
            ratio = high.mean()/low.mean()
            np.testing.assert_allclose(ratio,.5 if small else 2.)
            p["exact"] = (f.cdf if small else f.sf)(limit/ratio,dh,dl)
            assert lb<=p["exact"]<=ub
        result[visits] = p
    chosen = next((n for n in MENU if result[n]["lower"]>.8),None)
    print(name,null,alt,chosen,flush=True)
    return dict(visits=chosen,long=high.tolist(),short=low.tolist(),menu=result)


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    assert len(OBS.wave)==58
    rng = np.random.default_rng(783506)
    rows = {}
    for b in BANDS:
        for k in (("MIRIFlat","MIRIBand") if b=="adjacent" else ("MIRIFlat",)):
            for a,z in (("Three",k),(k,"Three")):
                rows["/".join([b,a,z])] = compare(b,a,z,rng)
    out.with_name("power.json").write_text(json.dumps(rows,allow_nan=False))
    out.write_text(json.dumps(dict(summary="MIRI variance comparisons on future independent repeat spectra. Remove the mean spectrum and independent band quadratics. Use one F test chosen before observation.")))
