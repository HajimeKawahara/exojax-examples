"""Check transmission, reference-state derivatives and CUDA timings."""
import json
import os
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from model import load, START, SCALE, NAMES


def run(names):
    art, grid, _, predict = load(names)
    x = jnp.asarray(START)
    scales = jnp.asarray(SCALE)
    if len(names) == 1:
        x = x.at[3].set(-3.)
    factors = jnp.ones((len(names), art.nlayer))
    objective = lambda p, a: jnp.sum((predict(p, a)/1000.-20.)**2)
    model = jax.jit(predict)
    value_grad = jax.jit(jax.value_and_grad(objective))
    step = jnp.array(np.random.default_rng(10724).normal(size=len(x))) * scales
    for name, fun in (("depth", model), ("cost", value_grad)):
        now = time.monotonic()
        value = jax.block_until_ready(fun(x, factors))
        print("Compiled", name, time.monotonic()-now)
        if name == "depth":
            y = np.asarray(value)
            assert np.all(np.isfinite(y)) and np.min(y) > x[0]
            print("Range", y.min(), y.max(), "ppm")
        else:
            loss, grad = value
            print("Cost", loss, "grad", dict(zip(NAMES,np.asarray(grad))))
        now = time.monotonic()
        for _ in range(8):
            jax.block_until_ready(fun(x, factors))
        elapsed = (time.monotonic()-now)/8.
        print("Seconds", name, elapsed)
    diff = []
    for h in (1.e-3, 1.e-4, 1.e-5):
        fd = (value_grad(x+h*step, factors)[0]-value_grad(x-h*step, factors)[0])/(2*h)
        diff.append(float(abs((grad @ step)/fd - 1.)))
    print("Directional derivative errors", diff)
    assert min(diff)<1.e-5
    dest = Path(os.environ["MCEG_RESULT"])
    np.savez(dest.with_name("reference.npz"), pred=y, p=x, grad=grad, derivative_error=diff)
    dest.write_text(json.dumps(dict(
        summary="CUDA transmission and gradient checked. Fit compressed data.",
        metrics=dict(gradient_error=dict(value=min(diff),unit="1"), time=dict(value=elapsed,unit="s")))))


if __name__=="__main__":
    run(tuple(sys.argv[1:]))
