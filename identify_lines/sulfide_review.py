"""Compare the two water width assumptions and exact compensated omissions."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sulfide_common import E,SAMPLES

LIMITS = ["unchanged","bound3","bound10","bound30","BT2","UCL"]


def measure(m,src):
    name = f"{src}Bound{m}"
    z = pd.read_csv(E/f"{name}_scores.csv").query("central>=2")
    if src=="eso":
        z = z.query("method=='dual' and power==60000")
        key = ["frame","component"]
    else:
        if src=="dual":
            z = z.query("tag=='rrSlit'")
        key = ["file","component","civil"]
    raw = z.pivot(index=["cut",*key],columns="proposal",values="projected")
    for cut,d in raw.groupby(level=0):
        for model in ("native","grid"):
            base = d.revert if model=="native" else 0.
            fixed = d.native_drop if model=="native" else d["drop"]
            for k in LIMITS:
                if k=="UCL" and m==86:
                    continue
                with_group = base if k=="unchanged" else d[f"{model}_with_{k}"]
                without = fixed if k=="unchanged" else d[f"{model}_{k}"]
                # Evaluate the two hypotheses on the same residuals. The second
                # contrast applies the same water adjustment on both sides.
                gain = pd.DataFrame(dict(core=base-without,same=with_group-without,
                                         width=d.revert),index=d.index)
                if src in ("rr","std"):
                    gain = gain.groupby("civil").median()
                yield dict(order=m,source=src,width=model,choice=k,cut=cut,n=len(gain),
                           keep=(gain.core>0).sum(),matched=(gain.same>0).sum(),
                           gain=gain.core.median(),same=gain.same.median(),
                           native=(gain.width>0).sum())


def figure(table):
    fig,axes = plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    for m,ax in zip((86,90),axes):
        a = table.query("order==@m and cut==.85 and choice in @LIMITS").copy()
        for src,color,label in [("rr","#0a766b","IGRINS"),("std","#84623c","IGRINS with standard"),
                                ("dual","#3f538e","2018 dual"),("eso","#3f538e","CRIRES+")]:
            b = a[a.source==src]
            if b.empty:
                continue
            for model,style in [("grid","--"),("native","-")]:
                g = b[b.width==model].set_index("choice").loc[LIMITS[:4]]
                assert g.n.nunique()==1
                name = f"{label} ({g.n.iloc[0]})" if model=="native" else None
                ax.plot([0,3,10,30],g.keep/g.n,style,color=color,marker="o",mfc="white",
                        markersize=4,lw=1.6,label=name)
        ax.set(ylim=(-.06,1.06),xticks=[0,3,10,30],xlabel="Allowed change in water strength (%)")
        ax.set_title("2.07405 μm  ·  Four lines" if m==86 else "1.98139 μm  ·  Seven lines")
        ax.legend(loc="center right",fontsize=8,frameon=False)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].set_ylabel("Fraction favoring H₂S")
    fig.suptitle("H₂S versus water compensation   |   Native (solid) and alternative (dashed) widths",fontsize=12)
    fig.savefig("sulfide_common.pdf",metadata={"CreationDate":None})


if __name__=="__main__":
    d = pd.DataFrame([r for m,sources in SAMPLES.items() for s in sources for r in measure(m,s)])
    d.to_csv("sulfide_bound.csv",index=False,float_format="%.9g")
    print(d.query("cut==.85 and choice=='bound10'").to_string(index=False))
    figure(d)
