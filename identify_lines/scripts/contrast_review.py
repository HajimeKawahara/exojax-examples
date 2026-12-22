"""Compare simultaneous A/B diagnostics on equal-weight nights."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = Path("mceg/evidence")
KEY = ["order","target","cut","tag","key"]


def read():
    data = pd.concat([pd.read_csv(p) for p in sorted(E.glob("ct[A-Z]*.csv"))],ignore_index=True)
    assert not data.duplicated(KEY+["day"]).any()
    assert np.isfinite(data[["q","gain","residual","prediction"]]).all().all()
    assert (data.q>=0.).all()
    assert data.groupby(["order","target","cut","day"]).residual.nunique().max()==1
    assert data[data.cut==0].groupby(KEY).day.nunique().eq(29).all()
    return data


def plot(d):
    sample = d.drop_duplicates(["order","target","cut","day"])
    opened = pd.read_csv(E/"open.csv")
    a = sample.merge(opened[["target","region"]],on="target",validate="m:1")
    order = a.sort_values(["region","order"])[["order","target"]].drop_duplicates()
    assert a.region.nunique()==18 and len(order)==21
    fig,ax = plt.subplots(figsize=(8,7.8))
    labels = []
    for j,(m,t) in enumerate(order.to_numpy()):
        z = a[(a.order==m)&(a.target==t)]
        labels.append(f"{t:.5f}    {int(m):3}")
        y = z[z.cut==0.]
        if y.margin.median()<55.:
            ax.axhspan(j-.48,j+.48,color="#f6efe4",lw=0)
        for k,offset,color,label in [(0.,.14,"#8497a3","All usable pixels"),
                                     (.85,-.14,"#006855","Transmission ≥ 0.85")]:
            w = z[z.cut==k]
            x = j+offset
            if k:
                ax.text(.97,x,str(len(w)),transform=ax.get_yaxis_transform(),ha="right",
                        va="center",fontsize=9,color="#263745")
            if w.empty:
                continue
            lo,med,hi = w.residual.quantile([.25,.5,.75]).values*100.
            if med < -10.:
                ax.text(-9.6 if not k else -6.8,j,f"← {med:.1f}",color=color,va="center",fontsize=8)
                continue
            ax.plot([lo,hi],[x,x],lw=1.6,color=color)
            ax.plot(med,x,"o",ms=4.5,color=color,label=label if j==1 else None)
    ax.axvline(0,color="k",lw=.8,alpha=.5)
    ax.set(yticks=np.arange(len(order)),yticklabels=labels,ylim=(len(order)-.4,-.9),
           xlim=(-10.,18.),xlabel="100 × residual in ln(A/B) within 7 km/s of the A position")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=7,labelsize=9)
    ax.legend(frameon=False,ncol=2,loc="lower left",bbox_to_anchor=(.0,1.0))
    ax.text(-.025,1.016,"µm     Order",transform=ax.transAxes,ha="right",size=9)
    ax.text(.99,1.016,"Nights¹",transform=ax.transAxes,ha="right",size=9)
    fig.suptitle("Simultaneous Luhman 16 A/B ratios in the 18 open regions",
                 fontsize=14,y=.982)
    fig.text(.035,.022,"Each point shows a median with the middle 50% of nightly values. The two cuts share exposures.\n"
             "¹ Nights retained at 0.85 out of 29. Shading marks an order edge. The 2.25475 µm ratio includes defective pixels.",fontsize=8)
    fig.tight_layout(rect=(.025,.06,.99,.96))
    fig.savefig("ratios.pdf",metadata={"CreationDate":None})


if __name__=="__main__":
    d = read()
    a = d.groupby(KEY).agg(nights=("day","size"),improved=("gain",lambda z:(z>0.).sum()),
              gain=("gain","median"),q=("q","median"),residual=("residual","median"),
              prediction=("prediction","median"),margin=("margin","median"),
              transmission=("transmission","median")).reset_index()
    a.to_csv("contrast_nights.csv",index=False,float_format="%.9g")
    print(len(a),len(d),d.day.nunique())
    plot(d)
