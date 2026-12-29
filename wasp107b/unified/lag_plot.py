"""Place the six G395H shift controls on the same score scale."""
import csv
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sampling_plot import read, DARK, INK, BLUE, RED, SOFT


def run():
    out = Path(os.environ["MCEG_RESULT"])
    data = read("uSOshape","molecular")["matched"]["gas"]
    check = read("uSOlineOdds","line_scores")["uSOshape"]
    names = dict(H2O="H₂O",CO2def="CO₂",CO="CO",CH4="CH₄",SO2="SO₂",CS2="CS₂")
    x = np.arange(-25,26)
    table = dict(shift_columns=x)
    fig,axes = plt.subplots(2,3,figsize=(12.5,6.8),sharey=True,sharex=True)
    fig.subplots_adjust(.07,.138,.985,.81,hspace=.38,wspace=.09)
    for ax,(gas,label) in zip(axes.flat,names.items(),strict=True):
        y,t = [np.array(data[gas][key]) for key in ("scan","forecast")]
        table[gas+"_observed"],table[gas+"_expected"] = y,t
        np.testing.assert_allclose([y[25],t[25]],
            [check["lines"][gas][k] for k in ("score","expected")],atol=1.e-5)
        ax.grid(axis="y",color=SOFT,lw=.9)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=INK,length=0,pad=5)
        ax.axvline(0,color="#acc0ca",lw=1.)
        ax.axhline(0,color="#acc0ca",lw=1.)
        ax.plot(x,y,color=BLUE,lw=1.6,label="Measured")
        ax.plot(x,t,color=RED,lw=1.8,ls="--",label="Predicted from the means")
        ax.plot(0,y[25],"o",ms=7,mec="white",mfc=BLUE)
        ax.plot(0,t[25],"D",ms=5,mec="white",mfc=RED)
        ax.set_title(label,loc="left",weight="bold",fontsize=13,color=DARK,pad=6)
        ax.set_title(f"{y[25]:+.2f}   /   {t[25]:+.2f}",loc="right",fontsize=11,color=INK,pad=6)
        ax.set(xlim=(-25.5,25.5),ylim=(-4.8,6.6),xticks=[-20,-10,0,10,20],yticks=[-4,-2,0,2,4,6])
        assert ax.get_ylim()[0]<np.min((y,t))<=np.max((y,t))<ax.get_ylim()[1]
    fig.text(.07,.94,"Do the absorption lines line up?",size=19,weight="bold",color=DARK)
    fig.text(.07,.893,"G395H detail after conditioning on 528 means. Values above each panel are measured / predicted at zero shift.",size=11,color=INK)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper right",frameon=False,
               bbox_to_anchor=(.99,.99),ncol=2,fontsize=11,labelcolor=DARK)
    fig.text(.016,.47,"Line score in noise units",size=12,color=DARK,rotation=90,va="center")
    fig.text(.52,.052,"Template shift in detector columns",size=12,color=DARK,ha="center")
    fig.savefig(out.with_name("lags.png"),dpi=160)
    with out.with_name("lags.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(table)
        writer.writerows(zip(*(np.round(v,6) for v in table.values()),strict=True))
    out.write_text(json.dumps(dict(summary="Six displaced line checks. Central scores reproduce the simultaneous forecast calculation.")))


if __name__=="__main__":
    run()
