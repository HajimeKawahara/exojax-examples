"""Carbon equilibrium null and quench boundary conditions with FastChem."""
from pathlib import Path
import json
import os
import sys

import numpy as np
import pyfastchem
from scipy.interpolate import RegularGridInterpolator

SYMBOLS = ["H2O1","C1O2","C1O1","C1H4","O2S1","H3N1","H2S1","H2","He","C1H1N1_hcn","C2H2"]
NAMES = ["H2O","CO2","CO","CH4","SO2","NH3","H2S","H2","He","HCN","C2H2","mu"]
ROOT = Path("work/chemistry")
METAL = np.arange(-1.,2.51,.25)
CARBON = np.array([.1,.18,.26,.34,.42,.5,.55,.62,.7,.8,.9,.98])
TEQ = np.r_[np.arange(300.,1000.,25.),np.arange(1000.,2001.,50.)]
LOGP = np.arange(-11.,2.01,.5)


def engine():
    return pyfastchem.FastChem(str(ROOT/"asplund_2009.dat"),str(ROOT/"logK_wo_ions.dat"),0)


def chemical_state(fc,solar,z,co,t,lp):
    # Vary C at fixed O. The metallicity parameter scales O/H and all
    # other heavy elements except carbon relative to Asplund (2009).
    abundance = solar.copy()*10.**z
    for k in ("H","He"):
        i = fc.getElementIndex(k)
        abundance[i] = solar[i]
    abundance[fc.getElementIndex("C")] = co*abundance[fc.getElementIndex("O")]
    fc.setElementAbundances(abundance)
    a,b = pyfastchem.FastChemInput(),pyfastchem.FastChemOutput()
    a.temperature,a.pressure = t,10.**lp
    status = fc.calcDensities(a,b)
    ids = [fc.getGasSpeciesIndex(k) for k in SYMBOLS]
    n = np.asarray(b.number_densities)
    fraction = n[:,ids]/n.sum(1,keepdims=True)
    values = np.column_stack([fraction,b.mean_molecular_weight])
    valid = (np.array(b.fastchem_flag)==0)&np.all(np.array(b.element_conserved)==1,axis=1)
    return np.log10(np.maximum(values,1.e-70)),valid,status


def generate(dest):
    fc = engine()
    solar = np.array(fc.getElementAbundances())
    temp,lp = np.meshgrid(TEQ,LOGP,indexing="ij")
    shape = (len(METAL),len(CARBON),*temp.shape)
    arr = np.empty((*shape,len(NAMES)))
    valid = np.empty(shape,bool)
    for i,z in enumerate(METAL):
        for j,c in enumerate(CARBON):
            vals,good,flag = chemical_state(fc,solar,z,c,temp.ravel(),lp.ravel())
            arr[i,j] = vals.reshape(*temp.shape,-1)
            valid[i,j] = good.reshape(temp.shape)
        print(z,valid[i].sum(),valid[i].size,flush=True)
    np.savez(dest/"equilibrium.npz",z=METAL,co=CARBON,t=TEQ,lp=LOGP,log=arr,ok=valid,names=NAMES)
    print("invalid",np.unique(np.where(~valid)[2],return_counts=True),flush=True)
    Path(os.environ["MCEG_RESULT"]).write_text(json.dumps(dict(
        summary="FastChem gas equilibrium grid compiled. Audit conservation and compare local and quenched predictions.",
        metrics={"states":dict(value=valid.size,unit="grid points"),
                 "invalid":dict(value=int((~valid).sum()),unit="grid points")})))


def lookup():
    f = np.load("work/thermo/equilibrium.npz")
    coords = [f[k] for k in ("z","co","t","lp")]
    values = f["log"]
    values[~f["ok"]] = np.nan
    return RegularGridInterpolator(coords,values)


if __name__=="__main__":
    generate(Path(sys.argv[1]))
