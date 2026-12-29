"""Repeat the frozen CH4 check on the same atmospheric samples with integrated stellar colors."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import time
import tempfile

import jax
import jax.numpy as jnp
import numpy as np

from detector import sample
from illumination import pixels, planets, response
from response import TEMPS as STARS
from planet import manifest, read_op
from trial import digest
from return_domain import limits_for
from return_projection import Sulfur, TEMPS, VARIANTS, arrays, band, hypothesis, layout, read, U


Q = STARS.index(4400)
assert len(STARS)==8


def operators(nu,k):
    light = dict(np.load(U/"uStar/light.npz"))
    high = dict(np.load(U/"uHiStar/light.npz"))
    args,v,dt,w = pixels(nu,variant=k)
    def grid(a,t):
        return np.interp(w,a["w"] if a is high else a["w"+str(t)],a["f"+str(t)])
    quiet,base = grid(high,4400),grid(light,4400)
    weights = []
    for i in range(16):
        if i==Q+8:
            weights.append(weights[Q])
            continue
        flux = grid(high,STARS[i-8]) if i>=8 else quiet*(grid(light,STARS[i])/base)
        op = response(*args,v,dt,flux)
        if not i:
            start = op.start
        np.testing.assert_array_equal(start,op.start)
        weights.append(op.weights)
    return jnp.asarray(start),jnp.asarray(np.stack(weights))


@jax.jit
def project(y,ops):
    apply = jax.vmap(sample,in_axes=(None,0,None))
    return jnp.stack([apply(a,b,y).T for a,b in ops])


def prepare(out):
    root = Path(tempfile.mkdtemp(dir="/dev/shm",prefix="wasp107-u-colors-"))
    engine = Sulfur()
    nu = np.asarray(engine.arts[0].nu_grid)
    labels,_,_,ys = zip(*planets(engine,[0.]))
    assert list(labels)==read("uChordBank","cases")["labels"]
    bank = dict(np.load(U/"uChordBank/light.npz"))
    table,errors = {},{}
    for name in VARIANTS:
        a,b = operators(nu,name)
        test = np.stack([np.asarray(project(y[:,0],[(a,b)]))[0] for y in ys],axis=1)
        full = np.stack(np.split(test,2,axis=-1))
        blocked = full*bank[name][:,:,:1]
        expected = bank[name][:,:,1:]
        np.testing.assert_allclose(blocked,expected,atol=1.e-5,rtol=0.)
        errors[name] = np.max(abs(blocked-expected))
        path = root/("mid"+name+".npz")
        np.savez(path,ix=layout()[0]["G395H"],start=a,weights=b)
        table[name] = digest(path)
        print(name,b.shape,errors[name],flush=True)
    out.with_name("ip.json").write_text(json.dumps(dict(folder=str(root),errors=errors,files=dict(mid=table))))
    return "Normalized PHOENIX responses times stellar counts match the direct blocked flux on twelve planets."


def run(out,source,*jobs):
    start = time.monotonic()
    engine = Sulfur()
    _,profile = hypothesis(engine,"CS2+loss285",3400)
    ix = layout()[0]["G395H"]
    book = manifest("uColorCal","ip")
    assert list(book["files"]["mid"])==VARIANTS
    ops = []
    for group,a,b in read_op(book,"mid"):
        np.testing.assert_array_equal(group,ix)
        ops.append((a,b))
    h = np.load(U/"uReturn/filter.npz")["weights"]
    fixed = source in ("fixed","linked")
    linked = source=="linked"
    if fixed:
        index = VARIANTS.index("narrow")
        ops = [ops[0],ops[index]] if linked else [ops[index]]
    old = {} if fixed or source=="-" else dict(np.load(U/source/"bounds.npz"))
    with np.load(U/"uChordBank/light.npz") as f:
        disk = [f[k][:,:,0] for k in VARIANTS]
    colors = dict(np.load(U/"uWeakShift/forecasts.npz"))
    use = arrays()[0]["use"]
    pars,quiet,lookup = [],[],{}
    for job in jobs:
        with np.load(U/job/"draws.npz") as f:
            j = sum(map(len,pars))
            pars.append(f["p"])
            lookup[job] = slice(j,j+len(pars[-1]))
            quiet.append(f["y"][:,ix])
    p = np.vstack(pars)
    p[:,20:22] = -30.,0.
    y = np.vstack(quiet)
    errors = np.zeros(2)
    shape = (3,len(STARS),len(STARS)) if fixed else (len(ops),3,3)
    if linked:
        from chord_link import methane, rates, ACTIVE, AREAS
        evaluate = methane(h,use,disk)
        shape = (2,2,len(ACTIVE),len(AREAS),len(STARS),len(STARS))
    data = np.full((len(p),*shape),np.nan)

    def save(rows,models):
        if linked:
            return evaluate(data,rows,models)
        if fixed:
            m = models[:,0,use,:]
            q = m[:,:,Q,None]
            for s,ratio in enumerate((colors["narrow"],*disk[index])):
                star = ratio[use]
                depth = q if not s else np.split(m,2,axis=2)[s-1]
                chord = .95*q+.05*depth*star
                weights = h[:,None]/(.95+.05*star)
                data[rows,s] = chord.transpose(0,2,1)@weights
            return
        errors[0] = max(errors[0],np.max(abs(models[:,0,:,Q]-y[rows])))
        assert errors[0]<1.e-5
        for i,k in enumerate(VARIANTS):
            m = models[:,i]
            q = m[:,:,Q]
            data[rows,i,0] = limits_for(h,q,colors[k],use)
            for s,a in enumerate(np.split(m,2,axis=2)):
                ratio = disk[i][s]
                data[rows,i,1+s] = limits_for(h,q,ratio,use,a*ratio[None,:,:])

    pending = None
    with ThreadPoolExecutor(1) as pool:
        for t in TEMPS:
            select = np.flatnonzero(p[:,1]==t)
            if not len(select):
                continue
            lines,mass = engine.traces(t,["CS2"])
            spectrum = band(engine,0,p[select[0]],lines,mass,profile)
            for i in range(0,len(select),12):
                rows = select[i:i+12]
                models = np.stack([np.asarray(project(spectrum(np.ones(8),p[j]),ops)) for j in rows])
                if pending:
                    pending.result()
                pending = pool.submit(save,rows,models)
                if i%480==0:
                    print(t,i,len(select),round(time.monotonic()-start,2),flush=True)
            del spectrum,lines,mass
        pending.result()
    assert np.isfinite(data).all()
    if linked:
        return rates(out,lookup,data)
    if fixed:
        from return_domain import fixed_star
        return fixed_star(out,lookup,data,STARS)
    combined,resolved = {},{}
    for job,rows in lookup.items():
        for i,k in enumerate(VARIANTS):
            key = job+"/"+k
            z = data[rows,i]
            if old:
                errors[1] = max(errors[1],np.max(abs(z[:,0]-old[key])))
                assert errors[1]<1.e-6
            combined[key] = z.min(axis=1)
            resolved[key] = z[:,2]
    np.savez_compressed(out.with_name("bounds.npz"),**combined)
    np.savez_compressed(out.with_name("resolved.npz"),**resolved)
    out.with_name("check.json").write_text(json.dumps(dict(n=len(p),errors=errors.tolist(),
        minimum=data.min(axis=(0,1)).tolist(),reference=source)))
    return "Frozen methane score with two stellar grids and the original channel colors over every specified state and response."


if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    result = prepare(out) if sys.argv[1]=="prepare" else run(out,*sys.argv[1:])
    out.write_text(json.dumps(dict(summary=result)))
