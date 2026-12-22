"""Retain weak methane and ammonia strengths by position, J and temperature."""

import numpy as np

from exojax.utils.constants import ccgs,hcperk

# The a0 tables terminate at J=16 for methane and J=14 for ammonia.
TEMPS = np.array([750.,900.,1100.,1300.,1430.,1550.,1800.,2000.])
STEP = .0025


class Bins:
    def __init__(self,b,pf,groups=17):
        self.groups = groups
        self.x = b*100.-20.+STEP*np.arange(round(140./STEP))
        self.q = np.interp(TEMPS,*pf)
        self.hist = np.zeros((len(TEMPS),len(self.x)*groups))

    def add(self,nu,a,g,el,j,y):
        ix = np.rint((nu-self.x[0])/STEP).astype(int)
        assert np.all((ix>=0)&(ix<len(self.x)))
        idx = self.groups*ix+np.minimum(self.groups-1,j)
        base = a*g/(8.*np.pi*ccgs*nu**2)
        for t,q,hist in zip(TEMPS,self.q,self.hist):
            if t in y:
                s = y[t]
            else:
                s = -base*np.exp(-hcperk*el/t)*np.expm1(-hcperk*nu/t)/q
            hist += np.bincount(idx,weights=s,minlength=len(hist))

    def save(self,tag,temps,lost):
        check = self.hist[np.searchsorted(TEMPS,temps)].sum(axis=1)
        np.testing.assert_allclose(check,lost,atol=0.,rtol=1.e-10)
        active = np.flatnonzero(self.hist[-1]>0)
        assert np.all(self.hist[:,active]>0.)
        np.savez_compressed(tag+"_weak.npz",nu=self.x[active//self.groups],j=active%self.groups,
                            temp=TEMPS,q=self.q,s=self.hist[:,active])
        print("Weak groups",len(active),check,flush=True)
