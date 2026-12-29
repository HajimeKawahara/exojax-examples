"""Expose the conserved 545 K examples and reproduce their full spectra."""
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from conserve import Budget, NAMES, Source, Sulfur
from sampling_plot import DARK, INK, SOFT, U, read

LAW = "CS2-deep-4-300"
BASE = "noiseThree-fullfree-frontCS~"+LAW


def plot(pressure,profiles,path):
    fig,axes = plt.subplots(1,2,figsize=(11,6),sharey=True)
    fig.subplots_adjust(left=.105,right=.97,top=.72,bottom=.21,wspace=.18)
    fig.text(.053,.914,"WASP-107 b   /   Two carbon sources for CS₂",size=18,weight="bold",color=DARK)
    fig.text(.053,.85,"Same 545 K temperature and prescribed CS₂ turnover. Each fit conserves C, H, O and S.",
             size=11,color=INK)
    colors = {"CH4":"#b94529","CS2":"#067c79","H2S":"#815488","SO2":"#325a90"}
    labels = ["CH₄","CS₂","H₂S","SO₂"]
    for ax,(model,x) in zip(axes,profiles.items(),strict=True):
        ax.set_title(model,color=DARK,fontsize=12,weight="bold",pad=10)
        ax.set(xscale="log",yscale="log",xlim=(1.e-5,100.),ylim=(1.e6,.001))
        ax.set_xticks([1.e-5,.001,.1,10.,100.],["0.00001","0.001","0.1","10","100"])
        ax.set_yticks([.001,.1,10.,1000.,1.e5,1.e6],["0.001","0.1","10","1,000","100,000","1,000,000"])
        ax.spines[:].set_visible(False)
        ax.tick_params(which="both",length=0,pad=6,colors=INK)
        ax.grid(color=SOFT)
        ax.set_xlabel("Mole fraction (ppm)",labelpad=8,color=DARK)
        ax.axhline(300.,ls=":",lw=1.1,color=INK)
        for (gas,color),label in zip(colors.items(),labels):
            ax.plot(1.e6*x[NAMES.index(gas)],1.e6*pressure,color=color,lw=2,label=label)
    axes[0].set_ylabel("Pressure (µbar)",labelpad=10,color=DARK)
    axes[0].legend(ncol=4,loc="center left",bbox_to_anchor=(-.11,-.31),frameon=False,labelcolor=DARK)
    fig.text(.53,.042,"Dotted line at 300 µbar. Profiles are illustrative.",size=10,color=INK)
    fig.savefig(path,dpi=160)
    plt.close(fig)


def run():
    out = Path(os.environ["MCEG_RESULT"])
    engine = Sulfur()
    grid = engine.load(545)
    pressure = engine.pressure
    rows,curves,checks = [],{},{}
    for job,carbon,levels in (("uCSStock","CO",["","@30","@0"]),("uCSStockCH4","CH4",[""]),
                              ("uCSTight","CO",["@10","@30","@40","@60"])):
        src = Source(carbon)
        src.cs_profile = LAW
        fn = Budget(star=3400,inventory=src,profile="front",constraint="limited",trace="CS2").forward(engine,grid,545)
        with np.load(U/job/"fits.npz") as spectra:
            for level in levels:
                k = BASE+level+"_545"
                p = np.asarray(read(job,"scores")[k]["p"])
                old = read(job,"sources")[k]
                assert old["precursor"]==carbon and p[1]==545
                y = fn(p)
                np.testing.assert_allclose(y,spectra[k+"_y"],rtol=0.,atol=1.e-6)
                x,(mu,h,he) = src.profile(pressure,p)
                np.testing.assert_allclose(x.sum(axis=0),1.,atol=1.e-12,rtol=0.)
                np.testing.assert_allclose([x[8],x[9]],[h,he])
                np.testing.assert_allclose(src.mass@x,mu,rtol=1.e-12)
                for gas,v in zip(NAMES,x):
                    np.testing.assert_allclose([v.min(),v.max()],old["range_vmr"][gas],atol=1.e-20)
                checks[job+"/"+k] = float(abs(y-spectra[k+"_y"]).max())
                for i,pr in enumerate(pressure):
                    rows.append([job,k,carbon,545,pr,mu[i],*x[:,i]])
                if (job,level)==("uCSStock","@30"):
                    curves["CO supplies carbon, 0.03 ppm CH₄"] = x
                if carbon=="CH4":
                    curves["CH₄ supplies carbon, fitted amount"] = x
    with out.with_name("layers.csv").open("w",newline="") as f:
        w = csv.writer(f)
        w.writerow(["job","state","carbon_source","temperature_K","pressure_bar","mean_molecular_mass_u",*NAMES,"inert"])
        w.writerows(rows)
    plot(pressure,curves,out.with_name("layers.png"))
    out.with_name("check.json").write_text(json.dumps(checks))
    out.write_text(json.dumps(dict(summary="Mole fractions and molecular mass for eight 545 K gas inventories. Check the original spectra on all channels.")))


if __name__=="__main__":
    run()
