"""Show the observed sulfur ambiguity at equal methane and temperature."""
import csv
import json
import os
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np

from budget import Source, NAMES
from model import composition
from retrieval import factors
from sampling_plot import BLUE, RED, DARK, SOFT, INK, read
from solve import best
from strata import INDEX


def profiles():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    source = Source("CO")
    elements = read("uEquilibrium3","equilibrium")["elements"]
    ref = read("uWeakAtoms","elements")
    solar = ref["solar"]
    p = np.geomspace(1.e-7,1.,281)
    base = "noiseThree-full"
    a = best("uWeakRetry",base+"ppb30").p
    b = best("uWeakInventory",base+"free-frontCS@30").p
    assert a[1]==b[1]==510 and a[6]==b[6]
    vmr = np.repeat(10.**a[INDEX,None],len(p),axis=1)
    vmr[:7] *= factors(p,"SO2","step",285.e-6)
    _,h2,he = composition(vmr,np.zeros(len(vmr)))
    data = [np.vstack((vmr,h2,he)),source.profile(p,b)[0][:10]]
    tab = {}
    for label,mix in zip(("Prescribed","Conserved"),data):
        atom = source.formula[:,:len(NAMES)]@mix
        np.testing.assert_allclose(mix.sum(0),1.,atol=1.e-10)
        h,c,o,s = atom[[elements.index(k) for k in "HCOS"]]
        q = {"bar":p,**dict(zip(NAMES,1.e6*mix)),
          "C/H":c/h/solar["C"],"O/H":o/h/solar["O"],"S/H":s/h/solar["S"],"C/O":c/o}
        for k in ("C/H","O/H","S/H","C/O"):
            if label=="Conserved":
                np.testing.assert_allclose(q[k],q[k][0],rtol=1.e-11)
            else:
                check = k.split("/H")[0]
                for j,row in [(80,"1e-05"),(-1,"1.0")]:
                    np.testing.assert_allclose(q[k][j],ref[row]["fits"]["Three/ppb30"][check])
        print(label,"H2O CH4 H2S SO2 CS2 C/H O/H S/H C/O")
        print(np.round([q[k][[80,-1]] for k in "H2O CH4 H2S SO2 CS2 C/H O/H S/H C/O".split()],5).T)
        tab[label] = q
    return tab


def run():
    out = Path(os.environ["MCEG_RESULT"])
    data = profiles()
    fig,axes = plt.subplots(1,3,figsize=(10.6,4.55),sharey=True)
    fig.subplots_adjust(left=.094,right=.968,bottom=.21,top=.74,wspace=.17)
    fig.text(.033,.914,"Two sulfur profiles at 510 K",weight="bold",color=DARK,fontsize=17)
    for ax,k,title in zip(axes,("SO2","H2S","S/H"),("SO₂  (ppm)","H₂S  (ppm)","Gas S/H  (× solar)")):
        ax.set_title(title,color=DARK,pad=9,fontsize=12)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=INK,pad=5)
        ax.grid(color=SOFT)
        for (label,q),color,ls in zip(data.items(),(RED,BLUE),("--","-")):
            ax.loglog(np.maximum(.001,q[k]),1.e6*q["bar"],ls=ls,c=color,lw=2.7,label=label)
        ax.set_ylim(1.e5,1.)
    axes[0].set_ylabel("Pressure  (µbar)",color=INK,labelpad=9)
    axes[0].set_xlim(.1,500)
    axes[1].set_xlim(.0006,100)
    axes[2].set_xlim(.1,20)
    axes[2].legend(loc="lower left",bbox_to_anchor=(-.5,1.22),ncol=2,
                   frameon=False,labelcolor="linecolor",handlelength=2.6)
    fig.text(.033,.04,"Both use 0.03 ppm CH₄ at the source. Values below 0.001 ppm are shown at that level.",color=INK)
    fig.savefig(out.with_name("sulfur.png"),dpi=180)
    with out.with_name("profiles.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["model",*next(iter(data.values()))])
        for label,v in data.items():
            w.writerows((label,*row) for row in zip(*v.values()))
    out.write_text(json.dumps(dict(summary="Pressure in bar, molecular abundances in ppm, elemental ratios to hydrogen in solar units. Illustrative profiles at fitted points.")))


if __name__=="__main__":
    run()
