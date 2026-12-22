"""Compare both orders at 1.51877 on common velocities with OH masked."""

import sys

import numpy as np
import pandas as pd

from check_atlas import C
from exojax.utils.information import orthramp
from lab_transfer import E,V,sample

TARGET = 1.51877
TEST = ["weaken","strengthen","narrow","wide","others","omit","no_nh3","no_ch4","no_h2s","no_feh"]


def compare(kind,mid,bvc,sweep=False):
    samples = {}
    for m in (118,119):
        fits = pd.read_csv(E/f"{kind}J{m}_fits.csv").set_index(["tag","file"])
        d = pd.read_csv(E/f"{kind}J{m}_profiles.csv")
        for (tag,f),g in d.groupby(["tag","file"]):
            name = f.rsplit(".",1)[0] if tag in ("rrSlit","rrPin") else f
            oh = C*np.log(mid/TARGET)+bvc.at[name]-fits.at[(tag,f),"rv"]
            r,tr = sample(g)
            a = np.column_stack([np.interp(V,g.v,g[k]) for k in TEST])
            samples.setdefault((tag,f,g.component.iloc[0],g.civil.iloc[0]),{})[m] = r,tr,a,oh
    for (tag,f,c,day),pair in samples.items():
        if len(pair)!=2:
            continue
        settings = [(0.,1),(16.,1)]
        if sweep:
            settings = [(m,k) for m in (0.,8.,12.,16.,20.,-1.) for k in (0,1,2)]
        for mask,degree in settings:
            use = np.logical_and.reduce([(tr>=.85)&(abs(V-oh)>mask) for _,tr,_,oh in pair.values()])
            center = use&(abs(V)<=6)
            if use.sum()<12 or center.sum()<2:
                continue
            # Equal weights. The interpolated points are correlated, so report
            # the change in mean square with no conversion to significance.
            base = np.polynomial.legendre.legvander(V/48.,degree)
            for m,(r,tr,a,oh) in pair.items():
                design = base
                if mask<0:
                    # The empirical widths already include both OH components.
                    u = (V-oh)/(4.27 if m==118 else 4.11)
                    g = np.exp(-.5*u*u)
                    design = np.column_stack([base,g,u*g])
                res = orthramp(r*use,design*use[:,None],a*use[:,None],np.ones(len(V)))
                gain = (2*np.asarray(res["score"])-np.asarray(res["q"]))/use.sum()
                for k,y,value,power in zip(TEST,a.T,gain,res["q"]):
                    extra = dict(degree=degree,power=float(power)/use.sum()) if sweep else {}
                    yield dict(file=f,tag=tag,component=c,civil=day,order=m,mask=mask,oh=oh,
                               points=use.sum(),center=center.sum(),obs=r[center].mean(),
                               proposal=k,change=y[center].mean(),gain=value,**extra)


if __name__=="__main__":
    oh = np.loadtxt("data/rousselot.dat")
    lines = oh[(abs(C*np.log(oh[:,0]/(TARGET*1.e4)))<80)&(oh[:,1]>800)]
    assert len(lines)==2
    mid = np.average(lines[:,0],weights=lines[:,1])*1.e-4
    bvc = pd.concat([pd.read_csv(E/(t+"_archive.csv")) for t in ("rrSpring","rrOuter","rrMarch")])
    bvc = bvc.set_index("file").bvc
    assert bvc.index.is_unique
    sweep = "--sweep" in sys.argv
    a = pd.DataFrame(r for k in ["rr","dual"] for r in compare(k,mid,bvc,sweep))
    keys = ["file","tag","proposal","mask"]
    if sweep:
        keys += ["degree"]
    assert a.groupby(keys).order.nunique().eq(2).all()
    if sweep:
        # Save date-level comparisons. Keep the two physical components separate.
        sample = pd.read_csv(E/"paired_edge.csv")
        z = a.query("degree==1 and mask in [0.,16.]").merge(
            sample,on=keys[:-1]+["order"],validate="1:1")
        assert len(z)==len(sample)
        np.testing.assert_allclose(z.gain_x,z.gain_y,atol=1.e-10)
        a["series"] = a.tag.replace({"rrMarch":"later","rrOuter":"later"})
        groups = ["series","component","civil","mask","degree","proposal","order"]
        days = a.groupby(groups)[["obs","change","gain","power"]].median().reset_index()
        days.to_csv("edge_sweep.csv",index=False,float_format="%.9g")
    else:
        a.to_csv("paired_edge.csv",index=False,float_format="%.10g")
