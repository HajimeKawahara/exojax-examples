"""Summarize the calibration tests, distinguishing wing from core support."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

E = "mceg/evidence/"
TESTS = {
    "nod76All":{2.34465:"sharpen no_ch4"},
    "nodExact76":{2.34201:"narrow weaken"},
    "nodFit77":{2.32392:"mix",2.32248:"mix"},
    "nodFit78":{2.29393:"mix",2.29338:"mix"},
    "nodFit79":{2.25475:"no_ch4",2.24378:"no_ch4"},
    "nodJ79":{2.24378:"narrow para others"},
    "nodFit81":{2.18466:"lab_pair"},"nodFit82":{2.18466:"lab_pair"},
    "nodFitBr":{2.16681:"no_nh3"},
    "nodFit83":{2.14736:"no_eight"},
    "nodFit86":{2.07405:"no_four"},"nodFit92b":{1.94519:"coverage"},
    "nodFit100":{1.78081:"no_nh3"},"nodFit101":{1.78081:"no_nh3"},
    "nodFit102":{1.75665:"virtual"},"nodFit103":{1.73535:"proposal"},
    "nodFit110":{1.62739:"cell"},
    "nodFit118":{1.51877:"narrow no_nh3"},"nodFit119":{1.51877:"narrow no_nh3"},
    "nodFit90":{1.98139:"no_seven"},"nodFitSpin":{1.78675:"spin"},
}


def scores():
    for name,sites in TESTS.items():
        src = pd.read_csv(E+name+"_scores.csv")
        fit = pd.read_csv(E+name+"_fits.csv")
        d = src.merge(fit[["file","tag","bounds"]],on=["file","tag"],validate="many_to_one")
        assert (d.cut==.85).all()
        for t,names in sites.items():
            for p in names.split():
                q = d[d.target==t]
                q = q[(q.proposal==p)|q.proposal.isna()]
                assert not q.duplicated(["file","tag"]).any()
                assert set(q.tag)=={"common","spatial","full"}
                common = q[q.central>=2].groupby("file").size()
                for mode,s in q.groupby("tag"):
                    core = s[s.file.isin(common[common==3].index)]
                    free = core[core.bounds==0]
                    yield dict(source=name,target=t,order=s.order.iloc[0],proposal=p,mode=mode,
                               all_profiles=len(s),scored=s.projected.count(),all_gains=(s.projected>0).sum(),
                               core=(s.central>=2).sum(),common_core=len(core),
                               core_gains=(core.projected>0).sum(),free=len(free),
                               free_gains=(free.projected>0).sum(),gain=core.projected.median(),
                               core_A=core[core.component=="A"].get("obs",pd.Series(dtype=float)).median(),
                               core_B=core[core.component=="B"].get("obs",pd.Series(dtype=float)).median(),
                               change=core.get("change",pd.Series(dtype=float)).median())


def figure():
    nod = pd.read_csv(E+"nod_contrast.csv").query("half==6 and dv==0 and target==1.78081").copy()
    nod["full_psf"] = nod.slit+nod.full
    nod["scaled_psf"] = nod.slit+nod.scaled
    nod["published"] = nod.slit+nod.gain
    daily = nod.groupby("day").median(numeric_only=True)
    d = pd.read_csv(E+"edge_repeat.csv").query("snr==5 and span==6")
    daily2 = d.groupby(["component","day"]).median(numeric_only=True)
    ink,blue,red,green = "#23394a","#0b658b","#af481e","#20816e"
    fig,axes = plt.subplots(2,1,figsize=(8.4,6.7))
    fig.subplots_adjust(left=.125,right=.95,bottom=.18,top=.82,hspace=.72)
    fig.text(.065,.933,"A calibration signal at 1.78081 µm",size=17,weight="bold",color=ink)
    fig.text(.065,.891,"Luhman 16    /    IGRINS orders 101 and 100    /    Core relative to the blue flank",size=10)
    for ax in axes:
        ax.tick_params(labelsize=8.5)
        ax.spines[["top","right"]].set_visible(False)
        ax.axhline(0,color="#92a4ac",lw=.9)
    ax = axes[0]
    ax.set_title("A/B contrast on 12 observing dates",loc="left",color=ink,size=11,weight="bold",pad=8)
    t = np.arange(len(daily))
    for i,(key,label,col) in enumerate([("slit","Shared",blue),("scaled_psf","Scaled",green),
                                      ("full_psf","Full nod",red),("published","Published",ink)]):
        ax.scatter(t+(i-1.5)*.145,daily[key],s=29,c=col,label=label,edgecolor="white",linewidth=.4)
    ax.set_xticks(t,[str(x)[4:6]+"/"+str(x)[6:] for x in daily.index])
    ax.set_ylabel("Difference in ln(A/B)")
    ax.legend(ncol=4,fontsize=8,frameon=False,loc="upper left",bbox_to_anchor=(0.,-.14))
    ax = axes[1]
    ax.set_title("Can other orders predict the excess in A?",loc="left",color=ink,size=11,weight="bold",pad=8)
    a = daily2.loc["A"]
    u = np.arange(len(a))
    ax.plot(u,a.measured,"o-",color=ink,ms=4,lw=1.2,label="Measured")
    ax.plot(u,a.prediction,"s-",color=blue,ms=3.7,lw=1.2,label="Predicted from other orders")
    ax.set_ylabel("Difference in ln(flux)")
    ax.legend(loc="upper left",frameon=False,ncol=2,fontsize=8)
    lo = min(a.measured.min(),a.prediction.min(),0.)
    ax.set_ylim(lo-.02,max(a.measured.max(),a.prediction.max())*1.3)
    ax.set_xticks(u[::3],[str(x)[4:6]+"/"+str(x)[6:] for x in a.index[::3]])
    ax.set_xlabel("2018 observing date")
    fig.text(.075,.034,"Top    The two spatial positions of a standard star give the full nod response. Scaling by the A/B separation\nreduces this correction. Each date combines matched exposures. Bottom    The same detector columns in other\nH orders supply a prediction on 29 dates. The excess is only partly explained. The red flank is truncated.",size=8.7)
    fig.savefig("nod_summary.pdf",metadata={"CreationDate":None})


if __name__=="__main__":
    d = pd.DataFrame(scores())
    assert set(pd.read_csv(E+"open.csv").target)<=set(d.target)
    d.to_csv("nod_summary.csv",index=False,float_format="%.8g")
    figure()
