"""Gas-phase equilibrium controls for enriched H2 atmospheres, using ExoGibbs."""
from importlib.metadata import distribution
from itertools import product
import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from exogibbs.api.chemistry import update_element_vector
from exogibbs.api.equilibrium import equilibrium_profile, EquilibriumOptions
from exogibbs.presets.fastchem import chemsetup
from trial import digest

GAS = {"H2":"H2","H2O":"H2O1","CO2":"C1O2","CO":"C1O1","CH4":"C1H4","SO2":"O2S1",
       "H2S":"H2S1","NH3":"H3N1","CS2":"C1S2","SO":"O1S1","OCS":"C1O1S1"}


def run(method="vmap_cold",eps="1.e-14"):
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    package = distribution("exogibbs")
    root = Path(package.locate_file("exogibbs"))
    files = ["api/equilibrium.py","api/chemistry.py","optimize/minimize.py","presets/fastchem.py",
             "data/fastchem/logK/logK.dat"]
    setup = chemsetup(silent=True)
    idx = [setup.species.index(k) for k in GAS.values()]
    solar = np.asarray(setup.element_vector_reference)
    metals = [i for i,k in enumerate(setup.elements) if k not in ("e-","H","He")]
    iC,iO,iS = [setup.elements.index(k) for k in "COS"]
    cool = list(product([410,450,480,510,545,580,630,700,790],np.logspace(-6,0,7)))
    deep = list(product(np.arange(900,2100,100),[.1,1.,10.,100.]))
    tp = np.array(cool+deep)
    T,P = jnp.asarray(tp.T)
    options = EquilibriumOptions(method=method,max_iter=1200,epsilon_crit=float(eps))
    @jax.jit
    def state(b):
        sol,diag = equilibrium_profile(setup,T,P,b,options=options,return_diagnostics=True)
        return sol.x[:,jnp.array(idx)],diag["converged"],sol.n@setup.formula_matrix.T,diag["final_residual"]
    values,valid,errors,residual = [],[],[],[]
    grid = list(product([1.,10.,30.,50.,100.,200.,300.],[.3,.55,.75,.95,1.1],[1.,3.]))
    for z,co,s in grid:
        b = update_element_vector(solar,metals,np.full(len(metals),z),
                 set_indices=[iC,iS],set_values=[z*solar[iO]*co,z*solar[iS]*s])
        x,ok,element,end = map(np.asarray,state(b))
        residual.append(end)
        err = (abs(element-np.asarray(b))/np.maximum(abs(np.asarray(b)),1.e-8)).max(1)
        valid.append(ok & np.isfinite(x).all(1) & (err<1.e-6))
        values.append(x)
        errors.append(err)
    x,ok = np.array(values),np.array(valid)
    assert ok.any()
    np.savez(out.with_name("thermo.npz"),gas=list(GAS),vmr=x,ok=ok,err=errors,tp=tp,grid=grid,residual=residual)
    meta = dict(method=method,epsilon=float(eps),package=package.version,source_sha={f:digest(root/f) for f in files},
                elements=list(setup.elements),solar=solar.tolist(),species=len(setup.species),
                valid=int(ok.sum()),total=ok.size)
    out.with_name("equilibrium.json").write_text(json.dumps(meta,indent=1))
    print(package.version,meta["species"],meta["valid"],meta["total"],flush=True)
    out.write_text(json.dumps(dict(summary="ExoGibbs gas equilibrium reference grid with element and convergence checks. No kinetic prediction.",
               metrics=dict(converged=dict(value=float(ok.mean()),unit="fraction")))))


if __name__=="__main__":
    import sys
    run(*sys.argv[1:])
