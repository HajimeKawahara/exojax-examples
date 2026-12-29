"""Use only already released spectra. Keep extraction and sampling choices separate."""
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np

from observations import inputs, means, total, Observation
from transport import kernels, continuum

ROOT = Path("work/gpu")
U = Path("work/unified")
VISITS = ("G395H","F322W2","F444W","SOSS","MIRI")
DEGREE = dict(F322W2=1,F444W=1,SOSS=2,MIRI=2)
WINDOWS = dict(F322W2=[(2.45,2.57)],F444W=[(4.01,4.07)],SOSS=[(1.61,1.74)],
               MIRI=[(6.40,6.72),(7.26,7.38)])


@lru_cache
def arrays():
    g = inputs()
    y = np.load(ROOT/"score/released.npy")
    np.testing.assert_allclose(g["b"]@y,g["u"],rtol=0.,atol=1.e-7)
    a = dict(np.load(ROOT/"visitArchive/released.npz"))
    a.update(np.load(ROOT/"visitSOSS/released.npz"))
    data = {}
    for k in VISITS[1:]:
        for variant in (["primary","Pegasus","tshirt"] if k.startswith("F") else ["primary"]):
            tag = k+"_"+variant+"_"
            v = np.loadtxt(BytesIO(a[tag+"source"].tobytes()))
            w = v[:,0]
            if k=="SOSS":
                # Two gaps and a nonuniform helium bin. Do not fill the gaps.
                width = np.gradient(w)
                width[:24] = np.minimum(width[:24],.0115*w[:24])
                width[21:23] = np.minimum(width[21:23],w[22]-w[21])
                width[24] = w[25]-w[24]
            elif k=="MIRI":
                np.testing.assert_allclose(v[:,1],.075)
                width = .15025
            else:
                width = 2.*v[:,1]
            e = np.array([w-width/2,w+width/2])
            z,s = v[:,-2:].T*1.e6
            assert (s>0.).all() and (np.diff(w)>0.).all()
            select = np.searchsorted(w,a[tag+"edges"].mean(0)-1.e-6)
            for name,t in [("depth",z),("error",s)]:
                np.testing.assert_allclose(t[select],a[tag+name],atol=1.e-7)
            if variant!="tshirt":
                np.testing.assert_allclose(e[:,select],a[tag+"edges"],atol=1.e-6)
            data[k if variant=="primary" else k+variant] = (e,z,s)
    dyrek = dict(np.load(ROOT/"dyrek/table.npz"))
    for k in ("Eureka","CASCADe","TEATRO"):
        e = dyrek["edges"]
        use = e.mean(0)>=5.
        data[k] = (e[:,use],*dyrek[k][use].T)
    pub = dict(np.load(ROOT/"singData/public.npz"))
    for k in ("F322W2","F444W"):
        e = data[k+"Pegasus"][0]
        np.testing.assert_allclose(data[k][0][:,:e.shape[1]],e)
    return g,y,pub,data


@lru_cache
def layout():
    g,_,pub,a = arrays()
    waves = {"G395H":g["wave"],"Sing":pub["wave"]}
    for k in (*VISITS[1:],"F322W2tshirt","F444Wtshirt","Eureka"):
        waves[k] = a[k][0].mean(0)
    groups = {}
    n = 0
    for k,v in waves.items():
        groups[k] = np.arange(n,n+len(v))
        n += len(v)
    groups["CASCADe"] = groups["TEATRO"] = groups["Eureka"]
    for k in ("F322W2","F444W"):
        groups[k+"Pegasus"] = groups[k][:len(a[k+"Pegasus"][1])]
    return groups,np.concatenate(list(waves.values()))


@lru_cache
def spec(mode,exclude=()):
    g,y,pub,_ = arrays()
    if exclude:
        assert mode in ("native","all")
        ok = mask_for("G395H",g["wave"],"",{"G395H":exclude})
        return Observation(y,total(g,"correlated"),g["wave"],mask=ok if mode=="all" else g["use"]&ok)
    if mode.startswith("sing"):
        from refits import extraction
        return extraction(pub,mode)
    c = total(g,"correlated")
    if mode=="means":
        return means(g,c)
    assert mode in ("all","native")
    return Observation(y,c,g["wave"],mask=None if mode=="all" else g["use"])


def mask_for(k,w,cut,omit):
    keep = np.ones(len(w),bool)
    if k=="MIRI" and cut!="full":
        keep &= w <= (11.8 if cut in ("core","inner") else 12.)
        if cut=="inner":
            keep &= w>=5.55
    if cut=="inner" and k=="F444W":
        keep &= w < 4.97
    if k=="SOSS":
        if cut=="inner":
            keep &= w>=1.13
        if cut=="noHe":
            keep &= abs(w-1.083)>.022
    for low,high in omit.get(k,[]):
        keep &= (w < low) | (w > high)
    return keep


class Sample:
    """Index once per transit. Profile only the declared nuisance directions."""
    def __init__(self, mode="native", cut="science", law="reported", level="offset",
                 camera="", miri="", omit=None, subset=VISITS, covariance=None):
        groups,_ = layout()
        data = arrays()[-1]
        self.ix,self.obs,self.remove,self.design,self.rows = {},{},{},{},{}
        n = 0
        for k in subset:
            if k=="G395H":
                obj = spec(mode,tuple((omit or {}).get(k,())))
                self.ix[k] = groups["Sing" if mode.startswith("sing") else k]
                x = np.empty((len(obj.data),0))
            else:
                key = k+camera if k.startswith("F") else ((miri or k) if k=="MIRI" else k)
                e,y,s = data[key]
                self.ix[k] = groups[key]
                w = e.mean(0)
                cov = kernels(s)[law] if covariance is None else covariance(k,w,s)
                keep = mask_for(k,w,cut,omit or {})
                obj = Observation(y,cov,w,mask=keep)
                order = DEGREE[k] if level=="poly" else (1 if level=="linear" else 0)
                x = continuum(w,order)[keep]
                if level=="none":
                    x = x[:,:0]
            self.obs[k],self.design[k] = obj,x
            self.remove[k] = np.linalg.qr(obj.white(x))[0]
            self.rows[k] = np.arange(n,n+len(obj.data))
            n += len(obj.data)
        self.data = np.concatenate([v.data for v in self.obs.values()])
        self.wave = np.concatenate([v.wave for v in self.obs.values()])

    def observe(self,y):
        return np.concatenate([v.observe(y[self.ix[k]]) for k,v in self.obs.items()])

    def white(self,value,project=True):
        pieces = []
        for k,v in self.obs.items():
            white = v.white(value[self.rows[k]])
            if project and self.remove[k].shape[1]:
                basis = self.remove[k]
                white = white-basis@(basis.T@white)
            pieces.append(white)
        return np.concatenate(pieces)

    def residual(self,y):
        return self.white(self.data-self.observe(y))

    def costs(self,y):
        z = self.residual(y)
        return {k:float(z[i]@z[i]) for k,i in self.rows.items()}

    def offsets(self,y):
        delta = self.data-self.observe(y)
        return {k:np.linalg.lstsq(v.white(self.design[k]),v.white(delta[self.rows[k]]),rcond=None)[0]
                for k,v in self.obs.items() if self.design[k].shape[1]}
