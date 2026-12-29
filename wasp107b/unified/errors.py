"""Joint refits with external noise scenarios suggested by four-visit transfer."""
from functools import lru_cache

import numpy as np
from exojax.utils.gpkernel import gpkernel_RBF

from passbands import Sample, DEGREE, VISITS, WINDOWS
from transport import continuum
from camera_terms import SCALES, camera

# Standard deviations in units of the reported errors, lengths in channels.
TRANSFER = dict(F322W2=(1.,8.),F444W=(.5,3.),SOSS=(2.,5.),MIRI=(2.,1.))


def law(k,w,s,rule):
    if rule.startswith(("MIRI","Camera")):
        from visit_errors import alternative
        return alternative(k,w,s,rule)
    if rule in SCALES:
        if k=="F322W2":
            return camera(w,s,rule)
        rule = "Mix"
    short = rule in ("ShortTransfer","ShortBare")
    if short:
        rule = rule.removeprefix("Short")
    amplitude,length = TRANSFER[k]
    if short and k=="F322W2":
        length = 3.
    width = 300.
    extra = np.zeros_like(s)
    if rule=="White":
        length = 0.
    elif rule=="Half":
        amplitude *= .5
    elif rule in ("Edge","Mix","Red"):
        # A red-end slope with 1000 ppm prior SD at 12 microns.
        if k=="MIRI":
            extra = np.maximum(w-10.5,0.)*1000./1.5
            amplitude,length = 1.,0.
        elif rule=="Edge" or (rule=="Mix" and k!="F322W2"):
            amplitude *= .5
    elif rule=="Narrow":
        width = 150.
    elif rule=="Bare":
        width = 0.
    elif rule=="Quoted":
        amplitude = 0.
    else:
        assert rule=="Transfer"
    c = np.eye(len(w))*(1.+amplitude**2)
    if length and amplitude:
        c = np.asarray(gpkernel_RBF(np.arange(len(w),dtype=float),length,amplitude**2,np.ones(len(w))))
    x = continuum(w,DEGREE[k])
    return c*np.outer(s,s)+width**2*(x@x.T)+np.outer(extra,extra)


@lru_cache
def selected(tag):
    rule,_,sub = tag.partition("-")
    kw = dict(level="none",covariance=lambda k,w,s:law(k,w,s,rule))
    if sub.startswith("drop"):
        assert sub[4:] in VISITS
        kw.update(subset=[v for v in VISITS if v!=sub[4:]],cut="full",mode="all")
    elif sub.startswith("omit"):
        kw.update(subset=[v for v in VISITS if v!=sub[4:]])
    elif sub=="silicate":
        kw.update(omit={"MIRI":[(8.,10.)]},cut="full",mode="all")
    elif sub in ("previous","priorfull","six","four","sixfull","fourfull"):
        limits = WINDOWS
        if sub.startswith("six"):
            limits = dict(MIRI=[(6.30,6.85)])
        elif sub.startswith("four"):
            limits = {k:[(4.52,4.82)] for k in ("G395H","F444W")}
        kw.update(omit=limits)
        if sub.endswith("full"):
            kw.update(cut="full",mode="all")
    elif sub in ("Eureka","TEATRO","CASCADe"):
        kw.update(miri=sub)
    elif sub in ("full","all","inner","noHe"):
        kw.update(cut=sub,mode="all" if sub in ("full","all") else "native")
    else:
        kw.update(mode=sub or "native")
    return Sample(**kw)
