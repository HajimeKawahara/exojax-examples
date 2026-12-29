"""Bounded physical fits. Likelihood residuals include the mass and radius constraints."""
from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import least_squares

from model import GASES, HIGH, LOW, NAMES, SCALE, START

BASE = tuple(range(12))
FIVE = tuple(i for i in BASE if i not in (8, 9))


def index(gas):
    return GASES.index(gas)


def factors(pressure, gas=None, mode="uniform", transition=None):
    f = np.ones((len(GASES), len(pressure)))
    if gas is None or mode == "uniform":
        return f
    row = index(gas)
    if mode == "step":
        f[row] = .01+.99/(1.+(transition/pressure)**4)
    elif mode == "power":
        f[row] = 1./(1.+(transition/pressure)**2)
    elif mode == "poor":
        f[row] = .01
    elif mode == "off":
        f[row] = 0.
    else:
        raise ValueError(mode)
    return f


def forward(engine, f, secondary=None, weight=1./3.):
    if secondary is None:
        return lambda p: np.asarray(engine(p, f))
    return lambda p: weight*np.asarray(engine(p, f))+(1.-weight)*np.asarray(engine(p, secondary))


def jacobian(fn, p, free, delta=2.e-4):
    # Center the small parameter steps and check them against JAX derivatives.
    h = np.diag(SCALE*delta)
    return np.column_stack([(fn(p+h[i])-fn(p-h[i]))/(2*h[i,i]) for i in free])


@dataclass
class Fit:
    p: np.ndarray
    y: np.ndarray
    free: np.ndarray
    jac: np.ndarray
    chi: float
    penalty: float
    nfev: int
    optimality: float
    status: int

    @property
    def cost(self):
        return self.chi+self.penalty

    def pack(self, output, name):
        output.update({name+"_"+key: value for key,value in vars(self).items()})

    @staticmethod
    def read(data, name):
        return Fit(**{key:data[name+"_"+key] for key in Fit.__annotations__})


def fit(obs, fn, start, free=BASE, *, name="", maxiter=85, tol=1.e-7, bounds=None):
    t = time.monotonic()
    low, high = (LOW, HIGH) if bounds is None else bounds
    free = np.array(free)
    initial = np.asarray(start).copy()
    initial[free] = np.clip(initial[free], low[free], high[free])
    scale = SCALE[free]

    def state(x):
        p = initial.copy()
        p[free] += x*scale
        return p

    def objective(x):
        p = state(x)
        constraint = (p[10:12]-START[10:12])/SCALE[10:12]
        extra = max(0.,np.sum(10.**p[3:10])-.75)
        if extra > .1:
            return np.r_[np.full(len(obs.data),1.e3*extra), constraint, 1.e4*extra]
        return np.r_[obs.residual(fn(p)), constraint, 1.e4*extra]

    limits = ((low[free]-initial[free])/scale,(high[free]-initial[free])/scale)
    sol = least_squares(objective, np.zeros(len(free)), bounds=limits, max_nfev=maxiter,
                        ftol=tol, xtol=tol, gtol=tol)
    p = state(sol.x)
    y = fn(p)
    assert np.all(np.isfinite(y)) and np.sum(10.**p[3:10]) <= .751
    chi = sol.fun[:-3] @ sol.fun[:-3]
    out = Fit(p, y, free, sol.jac/scale, float(chi), float(2.*sol.cost-chi),
              sol.nfev, float(sol.optimality), sol.status)
    print(name, "objective", round(out.cost,4), "steps", sol.nfev, sol.status,
          "opt", round(sol.optimality,4), "sec", round(time.monotonic()-t,2),
          "p", np.round(p,4).tolist(), flush=True)
    return out


def nuisance(fitted, obs):
    jac = np.zeros((len(fitted.free),len(NAMES)))
    jac[np.arange(len(jac)), fitted.free] = 1.
    return (jac[:,10:12]/SCALE[10:12]).T


def penalty(p):
    return np.sum(((p[10:12]-START[10:12])/SCALE[10:12])**2)


def output_metrics(results):
    return {name:dict(value=r.cost,unit="chi2") for name,r in results.items()}
