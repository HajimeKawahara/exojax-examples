"""Predict a spin pair from a tentative high-temperature blend."""

import numpy as np
import pandas as pd

from catalog import BASE, partition, states, strengths

UPPER = [227978,215550]
QLOW = [221668,209770]
PAIRS = {87:[(245884,233661)],100:[(198192,186527)],
         110:[(245878,233651),(198190,186525)],120:[(245876,233649)]}


def predict():
    # Keep the original assignment, the 2025 reassignment and the rejected
    # candidate distinct. A fitted intensity alone gives no new position.
    old = pd.read_csv("data/S0022407324000475-mmc1.csv",index_col="index")
    new = pd.read_csv("data/S002240732500175X-mmc1.csv",index_col="index")
    assert old.loc[5031,"quanta"].split()[6:9]==["15","10","6"]
    assert new.loc[5031,"action"].strip()=="reassigned"
    assert new.loc[5031,"quanta"].split()[6:9]==["10","2","9"]
    assert (new.loc[[5026,5027,19330,34616],"uc_nu_total"]<0).all()
    d = new.loc[19324]
    assert d.uc_nu_total>0 and d.uc_sw_total>0 and "-2" in d.quanta
    assert d.quanta.split()[-3:]==["15","10","6"]
    z = states()
    energy = z["pok"][UPPER]
    lower = z["w24"][QLOW]
    gap = np.subtract(*z["calc"][UPPER])
    assert np.all(z["g"][UPPER]==[93,31])
    # The assigned 2026 file retains the old empirical ortho energy and
    # a calculated para value. It supplies no new measured splitting.
    tab = pd.read_csv("data/S0022407326000270-mmc1.zip",sep=r"\s+",header=None,index_col=0)
    ids = [263695,247702]
    np.testing.assert_array_equal(tab.loc[ids,[6,7,8,3,9,10]],z["labels"][UPPER])
    assert tab.loc[ids,11].tolist()==["M","C"]
    np.testing.assert_allclose(tab.loc[ids[0],1],z["w24"][227978],atol=1.e-6,rtol=0.)
    trans = pd.read_csv("data/1H2-16O__UCLH2O296.trans.bz2",sep=r"\s+",
                        names=["u","l","A","ref"])
    q = trans.set_index(["u","l"]).loc[list(zip(ids,[255607,239606]))]
    s = strengths(296.,q.A.values,z["g"][UPPER],q.ref.values,lower,partition(BASE))
    # First moment of the unresolved doublet. The fitted feature may
    # contain additional blends and the fitted center need not be a moment.
    e = d.nu+np.average(lower+[0.,gap],weights=s)
    tests = dict(adopted=energy,assigned=tab.loc[ids,1].values,
                 fixed_para=energy[1]+np.array([gap,0.]),blend=e-np.array([0.,gap]))
    for case,upper in tests.items():
        center = np.average(upper-lower,weights=s)
        for m,pairs in PAIRS.items():
            for pair in pairs:
                lo = z["w24"][list(pair)]
                assert np.all(z["nlab"][list(pair)]>30)
                yield dict(case=case,order=m,lower=pair[0],partner=pair[1],
                           ortho=upper[0],para=upper[1],do=upper[0]-energy[0],dp=upper[1]-energy[1],
                           nu_o=upper[0]-lo[0],nu_p=upper[1]-lo[1],q_center=center,
                           q_residual=d.nu-center,q_sw=d.sw,q_ortho=s[0],q_para=s[1],
                           ratio=d.sw/s.sum(),sigma_sw=d.uc_sw_total)


if __name__=="__main__":
    pd.DataFrame(predict()).to_csv("spin_prior.csv",index=False,float_format="%.13g")
