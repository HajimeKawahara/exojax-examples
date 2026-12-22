"""Estimate band opacity in the remaining sites using ExoMolOP at R = 15000."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from inventory import C,COLUMN,LOW,HIGH,TEMPS,budget

E = Path("mceg/evidence")
GASES = {"CH3":"C1H3","H2O2":"H2O2","SiH2":"H2Si1","SiH4":"H4Si1",
         "NaOH":"H1Na1O1","SiO2":"O2Si1"}


def evaluate(path,chem,targets):
    with h5py.File(path) as f:
        gas = f["mol_name"][0].decode()
        tag = f["key_iso_ll"][0].decode()
        assert gas in GASES and path.name.startswith(tag)
        assert f["xsecarr"].attrs["units"]=="cm^2/molecule" and f["p"].attrs["units"]=="bar"
        w = f["bin_edges"][:]
        assert (np.diff(w)>0.).all()
        assert abs(1/np.median(np.diff(np.log(w)))-15000.)<2.
        i,j = np.searchsorted(w,[LOW,HIGH])
        w = w[i:j]
        p,t = f["p"][:],f["t"][:]
        xs = f["xsecarr"][:,:,i:j]
        assert (xs>=0).all() and np.isfinite(xs).all()
    table = RegularGridInterpolator((np.log(p),t),xs)
    if gas=="SiO2":
        # Independent normalization check with integrated OYT3 super-lines.
        superlines = np.load("data/superlines.npz")["1"]
        for k,temp in enumerate(TEMPS):
            integral = np.trapezoid(table([[0.,temp]])[0],w)
            ratio = integral/superlines[:,k+1].sum()
            print(gas,temp,ratio)
            assert abs(ratio-1.)<.03
    cap = budget(gas,chem)[0]
    for (c,mode),g in chem.groupby(["component","mode"]):
        # Interpolate abundances and T on a pressure grid with exact endpoints.
        # This is a vertical column above 10 bar, with no source function.
        g = g.sort_values("bar")
        assert (g.flag==0).all()
        b = np.geomspace(.03,10.,121)
        def interp(key):
            return np.interp(np.log(b),np.log(g.bar),g[key])
        vmr = interp(GASES[gas])
        assert vmr.max()<=cap
        cross = table(np.column_stack([np.log(b),interp("T")]))
        tau = COLUMN*np.trapezoid(cross*(vmr*2.3/interp("mmw"))[:,None],b,axis=0)
        for site in targets:
            v = C*np.log(1.e4/site/w)
            core = abs(v)<50.
            local = abs(v)<150.
            assert core.sum()>=4
            q = np.polyfit(v[local]/150.,tau[local],1)
            y = tau[core]-np.polyval(q,v[core]/150.)
            yield dict(gas=gas,source=tag,component=c,mode=mode,target=site,
                       vmr=vmr.max(),samples=core.sum(),peak=tau[core].max(),
                       contrast=abs(y).max(),peak_bin_velocity=v[core][np.argmax(tau[core])])


if __name__=="__main__":
    targets = pd.read_csv(E/"open.csv").target
    chem = pd.read_csv(E/"gas_abundances.csv")
    d = pd.DataFrame(row for p in sorted(Path("data/exomol").glob("*.xsec.TauREx.h5"))
                     for row in evaluate(p,chem,targets))
    assert len(d)==len(targets)*6*len(GASES) and set(d.gas)==set(GASES)
    print(d.groupby(["gas","mode"])[["peak","contrast"]].max().to_string())
    d.to_csv("cross_sections.csv",index=False,float_format="%.10g")
