"""Plot the 520 K Sing experiment and check the cost accounting."""
import csv
from pathlib import Path
import json
import os

import matplotlib.pyplot as plt
import numpy as np

from sampling_plot import DARK, BLUE, RED, INK, SOFT, read


def rows():
    fits = read("uFloorSing", "scores")
    parts = read("uFloorSingParts", "partition")
    for co in ("", "CO-upper-4-30~"):
        for view in ("sing", "means", "native", "full"):
            def costs(tag):
                key = "noiseMIRIFlat-"+view+co+"CS2-deep-4-300@"+tag
                fit = fits[key+"_520"]
                i = parts["names"].index("uFloorSing/"+key)
                q = [parts[c]["q"][i] for c in ("means", "extra")]
                if view in ("means", "native"):
                    measured = fit["chi"]["G395H"]
                    np.testing.assert_allclose(q[0] if view=="means" else sum(q),
                                               measured, rtol=0., atol=1.e-5)
                return np.array([fit["cost"], *q])
            ref = costs("off")
            for tag in ("30", "NEMESIS", "ATMO"):
                if co and tag=="30":
                    continue
                gain,mean,extra = ref-costs(tag)
                yield dict(co="upper" if co else "uniform", view=view, methane=tag,
                           gain=gain, matched_means=mean, within_bins=extra,
                           rest=gain-mean-extra if view=="native" else None)


def main():
    out = Path(os.environ["MCEG_RESULT"])
    data = list(rows())
    assert len(data)==20
    with out.with_name("gain.csv").open("w", newline="") as f:
        table = csv.DictWriter(f, fieldnames=list(data[0]))
        table.writeheader()
        table.writerows(data)
    native = [r for r in data if r["co"]=="uniform" and r["view"]=="native"]
    profiles = np.array([[r["gain"] for r in data if r["co"]=="uniform"
                          and r["view"]==v] for v in ("sing","means","native")])
    detail = np.array([[r[k] for r in native] for k in ("matched_means","within_bins","rest")])
    np.testing.assert_allclose(detail.sum(0),profiles[-1],atol=1.e-8)
    fig,axes = plt.subplots(1,2,figsize=(12.9,5.6))
    fig.subplots_adjust(left=.065,right=.985,bottom=.17,top=.735,wspace=.17)
    fig.text(.026,.93,"WASP-107 b    /    How the methane fit changes with G395H sampling",
             color=DARK,fontsize=17,weight="bold")
    fig.text(.026,.86,"520 K   ·   Uniform CO   ·   Declining CS₂   ·   Extra MIRI noise of 80 ppm",
             color=INK,fontsize=10.5)
    names = ["0.03 ppm","0.72 ppm   NEMESIS","0.93 ppm   ATMO"]
    for i,(ax,values) in enumerate(zip(axes,[profiles,detail])):
        ax.set_axisbelow(True)
        ax.grid(axis="y",lw=.85,color=SOFT)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6,colors=INK)
        ax.axhline(0.,color=INK,lw=1.)
        for j,(name,color) in enumerate(zip(names,[DARK,BLUE,RED])):
            bars = ax.bar(np.arange(3)+(j-1)*.282,values[:,j],width=.261,color=color,label=name)
            ax.bar_label(bars,fmt="%+.2f",padding=3,color=color,fontsize=9.5)
        ax.set_xticks(range(3), (["Sing et al.\n576 points","ExoSpecDB\n528 means",
                    "ExoSpecDB\n3,007 columns"] if not i else
                    ["528 means","2,479 within-bin\ncontrasts","Other visits\n+ constraints"]))
        ax.set_title(["Refit on each spectrum","Partition the matched-column fit"][i],
                     loc="left",pad=13,color=DARK,weight="bold",fontsize=12)
        ax.set_ylim([(-2.8,20.5),(-10.5,11.)][i])
        ax.set_ylabel("Improvement in Q over no methane",color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper right",
               bbox_to_anchor=(.99,.902),frameon=False,ncol=3,fontsize=10,labelcolor=INK,
               columnspacing=1.4,handlelength=1.25,handletextpad=.45)
    fig.text(.026,.028,"Positive values favor the indicated methane abundance. Only the two ExoSpecDB fits on the left share identical wavelength coverage and reduction.",
             fontsize=9.6,color=INK)
    fig.savefig(out.with_name("gain.png"),dpi=165)
    out.write_text(json.dumps(dict(summary="Refit improvement over methane omission and its partition for the matched columns. Comparisons on the same transit.")))


if __name__=="__main__":
    main()
