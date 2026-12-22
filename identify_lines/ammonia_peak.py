"""Check the NH3 end points and compare position profiles by observing date."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = "mceg/evidence/"


def verify(tag):
    old = pd.read_csv(E+f"nhStep{tag}.csv")
    if tag=="CRIRES":
        idx = ["civil","component"]
        log = pd.read_csv(E+"eso_split.csv").set_index("key")
        assert log.loc[old.file.unique(),"raw"].str.startswith("CRIRE.2023-01-02").all()
        ref = pd.read_csv(E+"esoWBand81_scores.csv").rename(columns={"frame":"civil"})
        s = ref.query("power==60000 and chip==53 and target==2.18466 and cut==.85 and method=='dual' and scale==1")
        tab = s.pivot(index=idx,columns="proposal",values="projected")
        expected = pd.DataFrame(dict(gain=tab.far-tab.far_pair_old,drop=tab.far-tab.far_pair_drop))
        d = old.copy()
    else:
        idx = ["file","method","order"]
        ref = pd.read_csv(E+f"beamCal{tag}.csv").query("cut==.85 and calibration=='finite'")
        expected = ref.pivot(index=idx,columns="alternative",values="gain").rename(columns={"old":"gain"})
        d = pd.read_csv(E+f"nhFit{tag}.csv")
    fields = ["gain","drop"]
    def end(a):
        return a.query("step==1 and shape=='fixed'").set_index(idx)[fields].sort_index()
    cur = end(d)
    assert cur.index.equals(expected.sort_index().index) and end(old).index.equals(cur.index)
    np.testing.assert_allclose(cur,expected[fields].sort_index(),atol=1.e-6)
    print(tag,len(cur),np.sign(cur).ne(np.sign(end(old))).sum().to_dict())
    if tag=="CRIRES":
        d["frame"],d["civil"],d["order"] = d.civil,20230102,53
    return d


def plot(d):
    fig,axes = plt.subplots(3,2,figsize=(8,7.5),sharex=True)
    fig.subplots_adjust(top=.855,bottom=.135,left=.108,right=.967,hspace=.44,wspace=.27)
    for i,(label,q) in enumerate([("2018  ·  AB",d.tag=="rrSpring"),
                                  ("2020–21  ·  A and B",d.tag.isin(["rrOuter","rrMarch"])),
                                  ("2023  ·  CRIRES+",d.tag=="CRIRES")]):
        for j,ax in enumerate(axes[i]):
            order,c = 81+j,"AB"[j]
            r = d[q&(d.component==c)] if i==2 else d[q&(d.order==order)&(d.method=="cross")]
            groups = "frame" if i==2 else "civil"
            a = r.groupby([groups,"shape","step"]).gain.median()
            t = a.unstack().xs("finite",level="shape")
            ax.axhline(0.,lw=.8,color="#667884")
            ax.axvline(1.,ls=":",color="#344f62")
            ax.plot(t.columns,t.T,color="#b3c9d7",lw=.9)
            for model,ls,color in [("fixed","--","#a64720"),("finite","-","#00576b")]:
                m = a.unstack().xs(model,level="shape").median()
                ax.plot(m.index,m.values,ls,color=color,lw=1.8,label=model)
            ax.set_title(label+"   /   "+(c if i==2 else f"order {order}"),fontsize=10,loc="left")
            ax.spines[["top","right"]].set_visible(False)
            ax.tick_params(labelsize=9)
            ax.set_xticks([-1.,0.,1.,2.,2.5])
    fig.suptitle("The NH₃ pair near 2.18466 μm",fontsize=16,x=.102,y=.971,ha="left")
    fig.text(.105,.906,"Median response with fixed line shape  (orange)  or fitted strength and width  (teal)",fontsize=10)
    fig.text(.022,.5,"Projected improvement over earlier positions",va="center",rotation=90)
    fig.text(.51,.074,"Fraction of the measured frequency change   (0 earlier, 1 laboratory)",ha="center",fontsize=10)
    fig.text(.109,.028,"Light curves show IGRINS dates or individual CRIRES+ frames from one night. Panel scales differ.",fontsize=8.5)
    fig.savefig("ammonia_peak.pdf")


if __name__=="__main__":
    d = pd.concat([verify(tag) for tag in ("CRIRES","Spring","Outer","March","Slit")],ignore_index=True)
    keys = ["tag","civil","component","method","order","shape"]
    a = d.groupby(keys+["step"])[["gain","drop","core","prediction","strength","width"]].median()
    current = a.xs(1.,level="step").copy()
    current["peak"] = a.gain.unstack().idxmax(axis=1)
    current["loss"] = a.gain.unstack().max(axis=1)-current.gain
    current.to_csv("ammonia_peak.csv",float_format="%.9g")
    plot(d)
