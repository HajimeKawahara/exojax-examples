"""Balanced supplemental proposals for poorly covered training sensitivities."""
import sys

import jax
import jax.numpy as jnp
import numpy as np

from atmosphere import F_INDEX, START, load_band, illuminate
from likelihood import ARMS
from sensitivity import configuration, relevant, evaluate
from trial import WORK, OUT, read, save

TARGETS = dict(nominal=range(6), linear=range(6), R100=(0,2,4), long=range(6),
               double=range(6), diagonal=range(6), S_core=range(2,6), M_raw=(4,5))


def combine(measures):
    out = []
    for name, keep in TARGETS.items():
        g,s,m = [d[name if relevant(b,name) else "nominal"] for b,d in zip("GSM", measures)]
        values = jnp.concatenate((g,g+s,g+s+m))
        out.extend(values[i] for i in keep)
    return jnp.stack(out)


def setup(thin, reference):
    parts, inputs = [], []
    for b in "GSM":
        (_,_,forward), data = load_band(b,"pack1",thin)
        functions, args = {}, {}
        for name in TARGETS:
            if relevant(b,name):
                idx, fn, a = configuration(b,name)
                functions[name] = fn
                args[name] = (idx,a)
        parts.append((b,forward,functions))
        inputs.append((data,args))

    def model(p,inputs):
        out = []
        for (b,forward,functions),(data,args) in zip(parts,inputs,strict=True):
            mu = illuminate(forward(p,data),data[-1],p[9],p[F_INDEX[b]])
            out.append({k:fn(mu[:,args[k][0]],args[k][1]) for k,fn in functions.items()})
        return combine(out)

    runner = jax.jit(jax.vmap(model, in_axes=(0,None)))
    def solve(p):
        x = np.concatenate([np.asarray(runner(jnp.asarray(p[i:i+8]),inputs)) for i in range(0,len(p),8)])
        if not np.isfinite(x).all():
            raise ArithmeticError("Nonfinite companion proposal")
        return x
    prev = read(WORK / reference / "sensitivity.json")["tests"]
    arms = [name+"_"+ARMS[j] for name,cols in TARGETS.items() for j in cols]
    balance = {gas:dict(z=[prev[name][gas]["z"][j] for name,cols in TARGETS.items() for j in cols])
               for gas in prev["nominal"]}
    return solve,arms,balance


def test():
    p = np.repeat(START[None],8,axis=0)
    p[:,1] = np.linspace(500.,1350.,len(p))
    p[:5,3:8][np.eye(5,dtype=bool)] = -np.inf
    solve,arms,_ = setup(2,"sensMain1")
    v = solve(p)
    del solve
    checks = []
    for b in "GSM":
        (_,_,fw),data = load_band(b,"pack1",2)
        raw = jax.jit(jax.vmap(fw,in_axes=(0,None)))(jnp.asarray(p),data)
        tests = {name:evaluate(b,p,raw,data[-1],name) for name in TARGETS if relevant(b,name)}
        checks.append(tests)
    y = np.stack([np.asarray(combine([{k:v[i] for k,v in d.items()} for d in checks])) for i in range(len(p))])
    err = float(np.max(abs(y-v)))
    print("Compared",v.shape,"maximum absolute error",err)
    np.testing.assert_allclose(y,v,rtol=0.,atol=1.e-5)
    save(OUT/"test.json",dict(arms=arms,states=len(p),error_nat=err))


if __name__ == "__main__":
    test()
