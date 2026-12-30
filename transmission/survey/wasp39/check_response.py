"""Benchmark fixed photon weights on a synthetic, G395H-like grid."""
import json
import os
from pathlib import Path
import resource
import time

import jax
import jax.numpy as jnp
import numpy as np
from exojax.postproc.response import ipgauss_variable_sampling
from exojax.utils.constants import c
from methods.photon_weighted_response.photon_response import Response, response


def benchmark():
    assert jax.config.x64_enabled
    device = jax.devices()[0]
    v = np.arange(-16384,16384)*.20
    grid = 2200.*np.exp(v/c)
    center = 46.*(np.arange(96)-47.5)
    width = np.linspace(35.,50.,len(center))
    x,q = np.polynomial.legendre.leggauss(6)
    nodes = 2200.*np.exp((center[:,None]+23.*x)/c)
    photons = 1.-.86*np.exp(-.5*((v+80.)/10.)**2)
    depth = .02 + .002*np.exp(-.5*((v+70.)/4.)**2) + .001*np.sin(v/37.)
    rv = -87.33

    def setup():
        start = time.perf_counter()
        op = response(grid,nodes,q,width,[rv],[1.],photons[None,:],extent=6.)
        return op,1000.*(time.perf_counter()-start)
    _, cold = setup()
    timings = [setup() for _ in range(4)]
    op = timings[-1][0]
    warm = np.median([v for _,v in timings])
    idx = op.start[:,None]+np.arange(op.weights.shape[1])
    ng = jnp.asarray(grid[idx])
    st = jnp.asarray(op.start)
    weights = jnp.asarray(op.weights)
    pts, phot, sig, quad, y = map(jnp.asarray,(nodes,photons,width,q,depth))

    def integrate(row,nu,f,sigma):
        return quad @ ipgauss_variable_sampling(row,nu,f,jnp.full_like(row,sigma),rv)
    rows = jax.vmap(integrate)
    denom = rows(pts,ng,phot[idx],sig)
    def direct(z,grid,flux,nodes,sigma,norm,start):
        i = start[:,None]+jnp.arange(grid.shape[1])
        return rows(nodes,grid,(flux*z)[i],sigma)/norm
    def cached(z,start,w):
        return Response(len(z),start,w).sample(z)
    def time_call(fn,*args):
        run = jax.jit(fn).lower(*args).compile()
        out = run(*args).block_until_ready()
        elapsed = []
        for _ in range(24):
            t = time.perf_counter()
            run(*args).block_until_ready()
            elapsed.append(1000.*(time.perf_counter()-t))
        return out, float(np.median(elapsed)), run.memory_analysis().temp_size_in_bytes
    ref, a, ma = time_call(direct,y,ng,phot,pts,sig,denom,st)
    pred, b, mb = time_call(cached,y,st,weights)
    cot = jnp.sin(jnp.arange(len(pred)))
    grad = jax.grad(lambda z: cot@cached(z,st,weights))(y)
    adjoint = op.matrix().T@np.asarray(cot)
    diff = float(np.max(np.abs(np.asarray(pred-ref))))
    adj = float(np.max(np.abs(adjoint-np.asarray(grad))))
    assert diff < 1.e-12 and adj < 1.e-12
    # Independent full-grid integrations at the stellar feature and both edges.
    sel = np.array([0,46,47,48,49,95])
    full = jax.vmap(integrate,in_axes=(0,None,None,0))
    num = full(pts[sel],jnp.asarray(grid),phot*y,sig[sel])
    truth = num/full(pts[sel],jnp.asarray(grid),phot,sig[sel])
    tail = float(np.max(np.abs(np.asarray(pred[sel]-truth))))
    assert tail < 1.e-9
    stats = device.memory_stats() or {}
    return dict(device=device.device_kind,pixels=len(center),samples=len(v),width=idx.shape[1],
                payload_bytes=op.start.nbytes+op.weights.nbytes,
                direct_ms=a,cached_ms=b,direct_temp_bytes=ma,cached_temp_bytes=mb,
                peak_device_bytes=stats.get("peak_bytes_in_use"),
                peak_process_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                build_ms=float(warm),first_build_ms=cold,warm_break_even=int(np.ceil(warm/(a-b))) if a>b else None,
                local_error=diff,full_error=tail,adjoint_error=adj)


if __name__=="__main__":
    report = benchmark()
    print(report)
    if "W39_JOB" in os.environ:
        (Path(os.environ["W39_JOB"])/"cost.json").write_text(json.dumps(report,indent=2))
