"""Bracket gas abundances on the two ExoJAX pressure profiles."""

import numpy as np
import pandas as pd
import pyfastchem as fc


def calculate(component, mode):
    data = np.load("data/op_"+component+"100.npz")
    # Rainout follows the gas from the deepest layer upward.
    p,t = data["pressure"][::-1],data["temp"][::-1]
    assert (np.diff(p)<0.).all()
    chem = fc.FastChem("data/fastchem/asplund_2020.dat","data/fastchem/logK.dat",
                       "data/fastchem/logK_condensates.dat",0)
    x,y = fc.FastChemInput(),fc.FastChemOutput()
    x.pressure,x.temperature = p,t
    x.equilibrium_condensation = mode!="gas"
    x.rainout_condensation = mode=="rainout"
    status = chem.calcDensities(x,y)
    print(component,mode,fc.FASTCHEM_MSG[status],min(np.ravel(y.element_conserved)),flush=True)
    gas = np.array(y.number_densities)
    vmr = gas/(p*1.e6/(1.380649e-16*t))[:,None]
    names = [chem.getGasSpeciesSymbol(i) for i in range(gas.shape[1])]
    d = pd.DataFrame(vmr,columns=names)
    np.testing.assert_allclose(vmr.sum(axis=1),1.,rtol=1.e-3)
    return d.assign(component=component,mode=mode,T=t,bar=p,flag=y.fastchem_flag,
                    conserved=np.min(y.element_conserved,axis=1),mmw=y.mean_molecular_weight)


if __name__=="__main__":
    d = pd.concat([calculate(c,mode) for c in "AB" for mode in ("gas","equilibrium","rainout")])
    d.to_csv("gas_abundances.csv",index=False,float_format="%.10g")
    print(d.groupby(["component","mode"])[["flag","conserved","mmw"]].agg(["min","max"]))
