"""Prior and likelihood columns for the five spent spectra."""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp, ndtr, ndtri

from carbon import Sulfur
from errors import selected
from family import hypothesis
from model import START, SCALE, HIGH, LOW
from passbands import VISITS, U
from solve import activity
from strata import CAP

TEMPS = [410,450,480,510,545,580,630]
LAWS = ("Edge","Transfer","Quoted")
SAMPLES = ("native","means","sing")
LABELS = [r+"-"+m for r in LAWS for m in SAMPLES]+["Edge-full","Transfer-full"]
REMOVE = {"gas":None,"noCH4":6,"noCO":5,"noCS2":22}


GRADIENT = ("upper","deep")


def free(model):
    if model in ("weak","weakBare",*GRADIENT):
        return [i for i in free("noCH4") if i!=22 or model!="weakBare"]
    return [i for i in (*range(12),14,22) if i!=REMOVE[model]]


def prior(u,model):
    lo,hi = np.r_[LOW,np.zeros(7),-12.],np.r_[HIGH,np.zeros(7),CAP[-1]]
    hi[3:10] = CAP[:7]
    p = np.zeros(23)
    ix = free(model)
    p[ix] = lo[ix]+(hi[ix]-lo[ix])*u
    p[1] = TEMPS[min(int(len(TEMPS)*u[1]),len(TEMPS)-1)]
    p[10:12] = START[10:12]+SCALE[10:12]*ndtri(ndtr(-5.)+(ndtr(5.)-ndtr(-5.))*u[ix.index(10):ix.index(11)+1])
    if model in ("weak","weakBare",*GRADIENT):
        p[6] = np.log10(3.e-8)
        if model=="weakBare":
            p[22] = -30.
    elif REMOVE[model] is not None:
        p[REMOVE[model]] = -30.
    return p


def spots(order):
    # Gauss-Legendre quadrature on the disk and the chord branches.
    t,w = np.polynomial.legendre.leggauss(order)
    f = .025*(t+1.)
    return np.r_[-f,f],np.log(np.tile(w/4.,2))


DELETED = [rule+"-"+sub for rule in LAWS[:2] for sub in ("four","six","previous","both")]
EXTERNAL = [rule+"-omitG395H" for rule in ("Mix","Transfer","Edge")]
COMMON = ["Edge-"+s for s in ("paired/SSS","paired/SEE","shift5","native","means","sing",
          "paired/EES","paired/ESE","paired/ESS","paired/SES","paired/SSE","shift3","shift4")]


G_VIEWS = ("full","native","means","sing")
DEPTH = ["CO/"+g for g in (*G_VIEWS,"dropG395H")]
FIFTH = [g+"/"+s for g in G_VIEWS for s in ("joint","dropF444W","dropMIRI")]


def likelihood(order,svd=False,windows=False,stellar=None,external=False,common=False,instrument=False):
    f,lw = spots(order)
    c = (activity(3400)[1] if stellar is None else stellar)[:,None]
    colors = (1.-np.minimum(f,0.)*c)/(1.+np.maximum(f,0.)*c)
    if svd:
        left,s,right = np.linalg.svd(colors,full_matrices=False)
        colors,coeff = left[:,:8],s[:8,None]*right[:8]
        np.testing.assert_allclose(colors@coeff,(1.-np.minimum(f,0.)*c)/(1.+np.maximum(f,0.)*c),atol=1.e-12,rtol=0.)
    def visit(obs,k):
        return evaluate(obs.obs[k],obs.ix[k])
    def evaluate(v,ix):
        if v.project is None:
            ix = ix[v.mask]
            project = np.eye(len(ix))
        else:
            project = v.project.toarray()
        w = jnp.array(v.white(project))
        data = jnp.array(v.white(v.data))
        ratios = jnp.array(colors[ix])
        def integral(y):
            pred = w@(y[ix,None]*ratios)
            z = data[:,None]-(pred@coeff if svd else pred)
            return jax.scipy.special.logsumexp(lw-.5*jnp.sum(z*z,axis=0))
        return integral

    if instrument:
        assert not (external or windows or common)
        g = [visit(selected("Three-"+m),"G395H") for m in G_VIEWS]
        other = [visit(selected("Three-full"),k) for k in VISITS[1:]]
        @jax.jit
        def instrument_terms(y):
            blue,red,soss,miri = [fn(y) for fn in other]
            retained = jnp.stack([fn(y) for fn in g])+blue+soss
            if instrument=="co":
                return jnp.concatenate((retained+red+miri,jnp.stack([blue+red+soss+miri])))
            extra = jnp.stack([red+miri,miri,red])
            return (retained[:,None]+extra).ravel()
        return instrument_terms
    if common:
        from common import measurements
        assert not external and not windows
        g = [evaluate(v,ix) for v,ix in measurements()]
        other = [visit(selected("Edge"),k) for k in VISITS[1:]]
        return jax.jit(lambda y:jnp.stack([fn(y) for fn in g])+sum(fn(y) for fn in other))
    if external:
        assert not windows
        visits = [[visit(selected(rule),k) for k in VISITS[1:]] for rule in EXTERNAL]
        return jax.jit(lambda y:jnp.stack([sum(fn(y) for fn in row) for row in visits]))
    g = [visit(selected("Edge-"+m),"G395H") for m in (*SAMPLES,"full")]
    ext = {rule:[visit(selected(rule),k) for k in VISITS[1:]] for rule in LAWS}
    red = {r:visit(selected(r+"-full"),"MIRI") for r in LAWS[:2]}
    if windows:
        short_g = visit(selected("Edge-four"),"G395H")
        omit = {rule:(visit(selected(rule+"-four"),"F444W"),
                      visit(selected(rule+"-six"),"MIRI"),
                      [visit(selected(rule+"-previous"),k) for k in VISITS[1:]])
                for rule in LAWS[:2]}

    @jax.jit
    def terms(y):
        base = jnp.stack([fn(y) for fn in g])
        main,extra,deleted = [],[],[]
        for rule,others in ext.items():
            cam,redcam,soss,miri = [fn(y) for fn in others]
            short = cam+redcam+soss
            main.append(base[:3]+short+miri)
            if rule in red:
                extra.append(base[3]+short+red[rule](y))
                if windows:
                    cut4,cut6,old = omit[rule]
                    a = short_g(y)+cam+cut4(y)+soss
                    b = cut6(y)
                    deleted.extend((a+miri,base[0]+short+b,base[0]+sum(fn(y) for fn in old),a+b))
        first = jnp.concatenate((*main,jnp.stack(extra)))
        return jnp.concatenate((first,jnp.stack(deleted))) if windows else first
    return terms


def direct(y,order,labels=LABELS):
    f,lw = spots(order)
    c = activity(3400)[1][:,None]
    models = y[:,None]*(1.-np.minimum(f,0.)*c)/(1.+np.maximum(f,0.)*c)
    @lru_cache(None)
    def one(v,ix):
        z = v.white(v.data[:,None]-v.observe(models[list(ix)]))
        return logsumexp(lw-.5*np.sum(z*z,axis=0))
    def calc(obs):
        return sum(one(v,tuple(obs.ix[k])) for k,v in obs.obs.items())
    return np.array([calc(selected(label)) for label in labels])


class Atmosphere:
    def __init__(self,ext="Grid",pt=285,limit=7,dtype=np.float32,response=None,model=None):
        main = ext=="Grid"
        jobs = ("uMid"+ext,"uShort"+ext,"uLongGuide2" if ext=="Guide" else "uLong"+ext)
        self.engine = Sulfur(jobs=jobs,
                            ip=response or "uIP"+("" if main else ext),grid="uCarbon"+("" if main else ext),dtype=dtype)
        self.profile = hypothesis(self.engine,"CS2+loss"+str(pt),0)[1]
        if model in GRADIENT:
            from strata import pattern
            self.profile = jnp.asarray(pattern(self.engine.pressure,"CO-"+model+"-4-30")[:7])
        self.load = lru_cache(limit)(self._load)

    def _load(self,t):
        tables = self.engine.load(t)
        lines,mass = self.engine.traces(t,["CS2"])
        return tables,lines,mass

    def __call__(self,p):
        tables,lines,mass = self.load(int(p[1]))
        x = jnp.full((1,len(self.engine.pressure)),10.**p[22])
        return self.engine.model(p[:15],self.profile,tables,(lines,x,mass))
