"""Show the prospective methane contrast and power, without fitting another transit."""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr, ndtri

from forecast import ROOT, read
from spectrum_plot import BLUE, GREEN, INK, RED, style


if __name__=="__main__":
    style()
    out = Path(os.environ["MCEG_RESULT"])
    a = read("methaneFiner/response.npz")
    w = read("singDesign/weights.npz")
    tests = json.loads((ROOT/"singDesign/planning.json").read_text())["designs"]
    base = dict(zip(a["names"],a["base"].T))
    fig = plt.figure(figsize=(12,5.1),layout="constrained")
    grid = fig.add_gridspec(2,2,width_ratios=(1.35,1))
    top = fig.add_subplot(grid[0,0])
    bottom = fig.add_subplot(grid[1,0],sharex=top)
    right = fig.add_subplot(grid[:,1])
    fig.suptitle("WASP-107 b    /    Testing methane in a future G395H observation",
                 color=INK,fontsize=15,fontweight="bold")
    for k,label,color in (("ATMO","ATMO values",BLUE),("NEMESIS","NEMESIS values",RED)):
        x = "means_"+k
        top.plot(w["wave"],base[x]-base[x+"_without_CH4"],lw=1.15,color=color,label=label)
    top.set(title="Methane contribution at fixed background",ylabel="Depth change (ppm)")
    top.legend(loc="upper left")
    top.tick_params(labelbottom=False)
    for ax in (top,bottom):
        ax.axvspan(3.28,3.36,color="#EEF3F6",zorder=-2)
        ax.set_xlim(3.05,3.45)
    bottom.axhline(0.,lw=.8,color=INK)
    right.axhline(.8,color=INK,ls="--",lw=.9)
    for name,label,color in (("native","Native",BLUE),("means","Means",RED),("extra","Extra only",GREEN)):
        k = "combined_"+name
        if name!="extra":
            bottom.plot(w["wave"],w[k]*100,color=color,lw=1.,label=label)
        r = tests[k]
        n = r["test"]["design"]
        x = np.linspace(1,42,501)
        y = ndtr(r["d"]*np.sqrt(x)+ndtri(r["test"]["size"]))
        right.plot(x,y,color=color,lw=2.,label=f"{label}   ({n})")
        right.scatter(n,r["test"]["checks"][str(n)]["power"],color=color,s=40,zorder=4)
    bottom.set(title="Weights on the same detector columns",xlabel="Wavelength (µm)",ylabel="Weight (%)")
    bottom.legend(loc="upper left")
    right.set(title="Worst power across the forecast set",xlabel="New independent G395H equivalents",
              ylabel="Rejection probability",ylim=(0,1.02),xlim=(0,42))
    right.legend(loc="lower right",title="Sufficient counts")
    fig.savefig(out.with_name("methane.png"))
    out.write_text(json.dumps(dict(summary="Predicted line contributions, future weights and designed power. All curves are model calculations.")))
