"""One ExoJAX atmosphere observed in all bandpasses, including alternatives."""
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from detector import sample
from exact import Mass
from grid import geometry, wavenumber_grid
from isotopes import partition
from model import atmosphere, composition
from opacity import GASES, BOUNDS
from passbands import U, layout
from trial import digest


def manifest(job,file):
    item = json.loads((U/job/(file+".json")).read_text())
    root = Path(item["folder"])
    assert root.parent in (Path("/dev/shm"),Path("work/scratch").absolute()) and root.name.startswith("wasp107-u-")
    return item


def matrix(job, key, t, dtype=np.float64):
    book = manifest(job,"grid")
    if "storage" in book:
        assert np.dtype(dtype)==np.dtype(book["storage"])
    record = book["files"][key]
    i = book["temps"].index(t)
    path = Path(book["folder"])/f"{key}-{t:g}.npy"
    if record is None:
        return jnp.zeros((book["nl"],book["nx"]),dtype=dtype)
    assert digest(path)==record["sha256"][i]
    return jnp.asarray(np.asarray(np.load(path,mmap_mode="r"),dtype=dtype))


def read_op(ip,band):
    result = []
    for k,sha in ip["files"][band].items():
        path = Path(ip["folder"])/(band+k+".npz")
        assert digest(path)==sha
        with np.load(path) as f:
            result.append(tuple(jnp.asarray(f[name]) for name in ("ix","start","weights")))
    return result


class Planet:
    def __init__(self,jobs=("uMidGrid","uShortGrid","uLongGrid"),ip="uIP",dtype=np.float64):
        assert jax.default_backend()=="gpu" and jax.config.x64_enabled
        self.dtype = dtype
        self.jobs = jobs
        self.arts = []
        ip = manifest(ip,"ip")
        index,functions = [],[]
        for job in jobs:
            book = manifest(job,"grid")
            band = book["band"]
            assert book["nx"]==ip["nx"] and tuple(book["limits"])==BOUNDS[band]
            nu = wavenumber_grid(*book["limits"],book["nx"],xsmode="premodit")[0]
            art = geometry(nu,book["nl"])
            mass = [book["files"][gas]["mass"] for gas in GASES[:7]]
            if not self.arts:
                self.temps = book["temps"]
                self.pressure = np.asarray(art.pressure)
                self.slope = book["slope"]
            np.testing.assert_array_equal(self.pressure,art.pressure)
            assert book["temps"]==self.temps and book["slope"]==self.slope
            self.arts.append(art)
            trans = atmosphere(art,[Mass(m) for m in mass],gradient=bool(self.slope))
            ops = read_op(ip,band)
            index.extend([ix for ix,_,_ in ops])
            functions.append((trans,jnp.array(mass),ops))
        ix = np.concatenate(index)
        np.testing.assert_array_equal(np.sort(ix),np.arange(len(layout()[1])))
        reorder = jnp.array(np.argsort(ix))
        self.uniform = jnp.ones((7,len(self.pressure)))

        @jax.jit
        def model(p,f,grids,extra=None,dust=None,background=None,carbon=None):
            result = []
            for b,((trans,masses,ops),xs) in enumerate(zip(functions,grids)):
                main,minor,bulk = partition(p,f,jnp.ones(2),masses)
                if carbon is not None:
                    # CO, CO2. ExoMol main species and 13CO use per-molecule
                    # line intensities. Only 13CO2 is reference-weighted.
                    main = main.at[2].set(f[2]*carbon[0,0])
                    main = main.at[1].set(f[1]*carbon[1,0])
                    rare = 10.**p[5]*f[2]*carbon[0,1]
                    minor = (rare,minor[1],minor[2]*carbon[1,1],*minor[3:])
                terms = list(zip(xs[7:],minor))
                if extra is not None:
                    lines,abundance,weight = extra
                    vmr = 10.**p[3:10,None]*f
                    bulk = composition(jnp.vstack((vmr,abundance)),jnp.r_[masses,weight])
                    terms.extend(zip(lines[b],abundance))
                if background is not None:
                    bulk = background
                if dust is not None:
                    grains,loading = dust
                    terms.extend((s,bulk[0]*v*q) for (s,v),q in zip(grains[b],loading))
                depth = trans(p,main,xs[:7],tuple(terms),bulk)
                result.extend(sample(start,w,depth) for _,start,w in ops)
            return jnp.concatenate(result)[reorder]
        self.model = model

    def load(self,t):
        assert t in self.temps
        with ThreadPoolExecutor(4) as pool:
            return tuple(tuple(pool.map(lambda gas:matrix(job,gas,t,self.dtype),GASES)) for job in self.jobs)

    def traces(self,t,names,jobs=("uMidBlend","uShortBlend","uLongBlend")):
        mass,rows = {},[]
        for art,job in zip(self.arts,jobs,strict=True):
            book = manifest(job,"grid")
            assert (len(art.pressure),len(art.nu_grid))==(book["nl"],book["nx"])
            for gas in names:
                rec = book["files"][gas]
                if rec:
                    mass[gas] = rec["mass"]
            rows.append(tuple(matrix(job,gas,t,self.dtype) for gas in names))
        return tuple(rows),jnp.array([mass[gas] for gas in names])

    @lru_cache
    def grains(self,candidates):
        from grains import mineral,components
        sets = []
        for name,radius_um in candidates:
            pdb = mineral(name)
            pdb.load_miegrid()
            r = float(radius_um)*1.e-4
            np.testing.assert_allclose(min(abs(np.log(pdb.rg_arr/r))),0.,atol=1.e-6)
            sets.append([components(art,pdb,r) for art in self.arts])
        return tuple(zip(*sets))
