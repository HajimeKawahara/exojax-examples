"""Compare fixed proposals on common pixels before taking any visit medians."""

import sys

import pandas as pd

METHANE = """restore/native strict/restore wide/restore strict_position/restore
strict/strict_position minor/old_minor hot_restore/hot hot_revised/hot_restore
joint/native far_joint/joint far_joint/far"""
RATIOS = """far/native opposite/native far_move/far move/native far/far_pair_old
far/far_pair_drop far_pair_lab/far mixture/drop mixture_move/drop_move
torch/native torch/half torch/drop torch/second torch/bt2 torch/insert
linked/native linked/remove low_and_linked/low_ch4 linked_co/native
linked_methane/native linked_shape/native linked_free/native linked_mixing/native
linked_intensity/native revert/native_drop revert/native_bound10
native_with_bound10/native_bound10 lab/native mix/native"""


def paired(name):
    d = pd.read_csv("mceg/evidence/"+name+"_scores.csv")
    ratio = "visit" in d
    eso = name.startswith("eso")
    if ratio:
        keys = ["visit","day"]
    else:
        if eso:
            d = d.query("power==60000 and method=='dual'")
        d = d.query("central>=2 and scale==1").rename(columns=dict(projected="gain",obs="residual"))
        d = d.assign(tag="traces" if eso else "dates",radius=50.)
        keys = ["frame","component"] if eso else ["file","civil"]
    for (t,tag,cut,radius),a in d.groupby(["target","tag","cut","radius"]):
        b = a.pivot(index=keys,columns="proposal")
        for pair in (RATIOS if ratio else METHANE).split():
            k,ref = pair.split("/")
            if k not in b.gain or ref!="native" and ref not in b.gain:
                continue
            if ((t==2.16681 and "pair" in pair) or
                    (t not in (2.32248,2.07405) and "move" in pair and "remove" not in pair)):
                continue
            def diff(x):
                return x[k]-(0. if ref=="native" else x[ref])
            z = pd.DataFrame(dict(gain=diff(b.gain),change=diff(b.change),fixed=diff(b.fixed),
                                q=b.q[k],obs=b.residual[k]-(0 if ref=="native" else b.change[ref])))
            if "retained" in a:
                z["retained"] = b.retained[k]
            assert z.gain.notna().all()
            if not eso:
                z = z.groupby("day" if ratio else "civil").median()
            yield dict(source=name,target=t,tag=tag,radius=radius,cut=cut,pair=pair,n=len(z),
                       wins=(z.gain>0.).sum(),**z.median().to_dict())


if __name__=="__main__":
    out,*names = sys.argv[1:]
    d = pd.DataFrame(v for n in names for v in paired(n))
    d.to_csv(out,index=False,float_format="%.10g")
    print(len(d),d.target.nunique(),d.source.nunique())
