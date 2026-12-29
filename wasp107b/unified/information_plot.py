"""Plot a matched five-visit experiment using existing posterior updates."""
import csv
import json
import os
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from atlas import BLUE, RED, DARK, INK, U


ROWS = [
    ("means","528 overlap means"),("add_weighted","Inverse variance means"),
    ("add_shift","Displaced bin edges"),("add_width3","Groups of three columns"),
    ("add_width2","Groups of two columns"),("add_cal","Means + calibration"),
    ("add_CO","Means + CO"),("add_COOnly","Means + isolated CO"),
    ("add_H2O","Means + H₂O"),("add_CH4","Means + CH₄"),
    ("add_CH4Only","Means + isolated CH₄"),("add_lines","Means + eight line patterns"),
    ("remove_lines","Native less eight patterns"),("native","3,007 native columns")]
LAWS = ["Mix","Edge","Transfer"]


def read(src):
    data = {}
    for kind in ("Phase","Clean"):
        file = U/(src[:-3]+kind+"Atoms")/"elements.json"
        records = json.loads(file.read_text())["1.0"]
        for law in LAWS:
            for key,d in records[law+"-"+src].items():
                name = (law,key)
                if name in data:
                    np.testing.assert_allclose([data[name][k] for k in d],list(d.values()),
                                               atol=1.e-7,rtol=1.e-6)
                data[name] = d
    return data


def run(*sources):
    out = Path(os.environ["MCEG_RESULT"])
    summaries = {s:read(s) for s in sources}
    colors = [BLUE,RED,"#6053a2"]
    fig,axes = plt.subplots(1,3,figsize=(12.2,7.1))
    fig.subplots_adjust(left=.229,right=.977,top=.821,bottom=.159,wspace=.16)
    fig.text(.048,.932,"What do the extra G395H columns change?",fontsize=18,color=DARK,weight="bold")
    fig.text(.048,.889,"One atmospheric model   /   Same four external transits and matched G395H support   /   Mix errors",
             fontsize=10,color=INK)
    assert len(sources)<=len(colors)
    data = []
    for j,(s,book) in enumerate(summaries.items()):
        assert s.startswith("uGas") and s.endswith("Ref")
        for i,(tag,label) in enumerate(ROWS):
            for law in LAWS:
                group = {k:v for (l,k),v in book.items() if law==l and
                         (k==tag or tag in ("add_shift","add_width3","add_width2") and k.startswith(tag))}
                assert len(group) in (1,2,3,9)
                for k,v in group.items():
                    ok = v["ess"]>=100 and max(v["sd"],v["peak"])<.1
                    data.append(dict(source=s,law=law,group=tag,measurement=k,**v,supported=ok))
                    if law!="Mix":
                        continue
                    y = i+.17*(j-.5*(len(sources)-1))
                    for key,a in zip(("ratio","above","kl"),axes):
                        a.scatter(v[key],y,s=35 if len(group)==1 else 20,marker="o" if ok else "x",
                                  c=colors[j],alpha=.94 if ok else .62,zorder=3,lw=1.)
    for i,(a,title) in enumerate(zip(axes,["Mean gas C/O at 1 bar","P(CH₄ ≥ 1 ppm)","KL from native (nat)"])):
        a.set_title(title,color=DARK,fontsize=11,pad=10,weight="bold")
        a.set_yticks(range(len(ROWS)),[r[1] for r in ROWS] if i==0 else [],color=DARK,fontsize=9)
        a.set_ylim(len(ROWS)-.5,-.5)
        a.tick_params(length=0,axis="y",pad=7)
        a.tick_params(axis="x",colors=INK,labelsize=9)
        a.set_axisbelow(True)
        a.grid(axis="x",lw=.6,color="#d7e2e7")
        a.spines[["left","right","top","bottom"]].set_visible(False)
        for row in (0,11,13):
            a.axhspan(row-.48,row+.48,color=BLUE,alpha=.07,lw=0)
        for row in (4.5,11.5):
            a.axhline(row,color="#bcced5",lw=.8)
        a.set_xlim(min(a.get_xlim()[0],0.),a.get_xlim()[1])
    handles = [Line2D([],[],marker="o",ls="",color=c,label="Integration "+s[4:-3]) for c,s in zip(colors,sources)]
    handles.append(Line2D([],[],marker="x",ls="",color=INK,label="Low numerical support"))
    fig.legend(handles=handles,ncol=len(handles),loc="upper left",bbox_to_anchor=(.039,.104),frameon=False,fontsize=9)
    fig.text(.048,.029,"Points in a row vary integration seed or bin origin. These are posterior estimates on the same measurements. The spread excludes physical uncertainty.",
             fontsize=8.8,color=INK)
    fig.savefig(out.with_name("information.png"),dpi=175)
    plt.close(fig)
    with out.with_name("information.csv").open("w") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    out.write_text(json.dumps(dict(summary="Matched sampling and added line patterns on one transit, conditioning on the same four others. Include support diagnostics and perturbations of bin boundaries.")))


if __name__=="__main__":
    run(*sys.argv[1:])
