"""Show the six predicted K-band windows on both CRIRES+ nights."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_pairs import BLUE, INK, ORANGE, limits, panel

CASES = [(2.44152,"395357"), (2.09493,"203869"), (2.08698,"198288"),
         (2.08420,"116964 + 164137"), (2.02351,"153353 + 169454"),
         (1.995506,"203836 + 192707")]


def plot():
    def read(tag):
        return pd.concat(pd.read_csv(f"mceg/evidence/{name}_{tag}.csv")
                         for name in ("esoRed","esoWater"))
    d,s = read("samples"),read("scores")
    fig = plt.figure(figsize=(10.5,11))
    def text(x,y,label,size=10,color=INK,**opts):
        fig.text(x,y,label,color=color,fontsize=size,**opts)
    text(.044,.958,"K-band predictions in two CRIRES+ observations",18,weight="bold")
    text(.045,.933,"Luhman 16AB, one extraction per night. Each panel uses a direct ExoJAX spectrum at R = 40,000.")
    text(.045,.906,"Observed − model",10,BLUE,weight="bold")
    text(.226,.906,"Fixed water response",10,ORANGE,weight="bold")
    text(.46,.906,"Gaps indicate excluded samples. Flux scales match across each row.",9)
    for xpos,title in [(.045,"Window and upper IDs"),(.414,"1 January 2023 UTC"),(.792,"2 January 2023 UTC")]:
        text(xpos,.867,title,10,weight="bold",ha=("left" if xpos<.1 else "center"))
    for i,(t,label) in enumerate(CASES):
        bottom = .744-.119*i
        variant = "link642" if t < 2 else "endpoints"
        def choice(x):
            return x[(x.target==t)&(x.proposal==variant)&(x.order!=86)]
        g = choice(s)
        a = choice(d).rename(columns={"response":"delta"})
        text(.045,bottom+.065,f"{t:.6f} µm",11,weight="bold")
        text(.045,bottom+.044,label,9)
        text(.045,bottom+.021,"W2024" if t>2 else "642.64 cm⁻¹ link",9,ORANGE)
        for j,std in enumerate([310,19]):
            q = a[a.standard==std].sort_values("v")
            assert (np.diff(q.v)>.99).all()
            y = q.set_index(np.round(q.v-q.v.min()).astype(int))
            y = y.reindex(np.arange(y.index.max()+1))
            ax = fig.add_axes([.25+.378*j,bottom,.325,.094])
            panel(ax,y,limits(a),i==5)
        assert len(g)==6 and g.free_gain.min()>0
    text(.045,.085,"The model uses IGRINS control regions for the atmosphere and CRIRES+ controls for mixing and calibration.",9)
    text(.045,.066,"The first five windows are from Ishikawa et al. (2025). The final test is a companion line with disputed absolute energies.",9)
    text(.045,.047,"Only the preceding standard is shown. The supplemental standard on 2 January gives the same sign of improvement.",9)
    text(.045,.028,"Based on observations collected at the European Southern Observatory under ESO programme 110.23RW.002.",9)
    fig.savefig("crplus.pdf",metadata={"CreationDate":None})
    fig.savefig("crplus.png",dpi=165)
    plt.close(fig)


if __name__=="__main__":
    plot()
