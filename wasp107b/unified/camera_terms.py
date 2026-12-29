"""F322W2 residual covariance alternatives using the same ExoJAX kernels."""
import numpy as np
from exojax.utils.gpkernel import gpkernel_RBF

from transport import continuum

SCALES = {"Three":(0.,1.),"ThreeHalf":(0.,.5),"TwoScales":(1.,.5),"Both":(1.,1.),"EqualHalf":(.5,.5)}


def camera(w,s,rule):
    x = continuum(w,1)
    c = np.diag(s**2)+300.**2*(x@x.T)
    for a,l in zip(SCALES[rule],(8.,3.)):
        if a:
            g = gpkernel_RBF(np.arange(len(s),dtype=float),l,a**2,np.zeros(len(s)))
            c += np.asarray(g)*np.outer(s,s)
    return c
