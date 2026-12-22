"""Test fixed line changes on the two observed traces at matching columns."""

import sys

import numpy as np
import pandas as pd

from rr_science import C,orthramp_gaussian,whitening


def contrast(a,b,names):
    # Keep each trace on its own wavelength solution. The small wavelength
    # difference in CRIRES+ is also present in the model and in the sky modes.
    def arm(d):
        y = d["pred"].clip(.05)
        r = np.log((1+d["resid"]/y).clip(.01))
        g = np.column_stack([np.log1p(d["response"][k]/y) for k in names])
        modes = np.column_stack([d["control"],.3*d["shift"]])/y[:,None]
        return r,g,modes,d["error"]/y
    ar,ag,am,ae = arm(a)
    br,bg,bm,be = arm(b)
    valid = a["good"]&b["good"]&(a["pred"]>.05)&(b["pred"]>.05)
    valid &= np.isfinite(ar+br+ae+be)&(abs(ar)<.7)&(abs(br)<.7)
    train = valid&a["train"]&b["train"]
    if train.sum()<50:
        return
    r,g = ar-br,ag-bg
    floor = max(.006,1.4826*np.median(abs(r[train]-np.median(r[train]))))
    white,_ = whitening(r,np.sqrt(ae**2+be**2+floor**2),train)
    tr = np.minimum(a["tr"],b["tr"])
    x = .5*(a["x"]+b["x"])
    span = a["x"]+a["info"]["rv"]-b["x"]-b["info"]["rv"]
    return x,r,g,tr,valid,white,np.column_stack([am,bm]),floor,span


def compare(data,t,names,key):
    if data is None:
        return
    x,r,g,tr,valid,white,modes,floor,span = data
    v = x-C*np.log(t)
    for cut in (.18,.35,.65,.85):
        for radius in (50.,85.):
            use = valid&(tr>=cut)&(abs(v)<=radius)
            core = use&(abs(v)<=6.)
            n = use.sum()
            if n<12 or core.sum()<2:
                continue
            w = white(use)
            size = max(128,1 << (int(n)-1).bit_length())
            def pad(y):
                return np.pad(w(y),[(0,size-n),(0,0)][:y.ndim])
            h = np.column_stack([np.ones_like(v),v/radius])
            z = orthramp_gaussian(pad(r),pad(h),pad(g),np.ones(size),gaussian_modes=pad(modes))
            meta = dict(**key,target=t,cut=cut,radius=radius,n=n,core=core.sum(),noise=floor,
                        residual=r[core].mean(),tr=tr[core].mean(),grid_gap=span[core].mean())
            for i,k in enumerate(names):
                q = float(z["q"][i])
                yield dict(**meta,proposal=k,q=q,gain=2*float(z["score"][i])-q,
                           change=g[core,i].mean(),fixed=w(g[:,i])@(2*w(r)-w(g[:,i])))
            if "linked" in names and cut>=.65:
                from exojax.utils.information import orthramp_compare
                from r22_joint import CO,METHANE,OTHER,TESTS
                a,b = z["normal_residual"],z["normal_responses"]
                free = CO+METHANE+OTHER
                cases = dict(co=CO,methane=METHANE,shape=OTHER,free=free,
                             mixing=free+["lab"],intensity=free+["remove"])
                assert names[:len(TESTS)]==TESTS
                result = orthramp_compare(a,b,b[:,:len(TESTS)],np.ones(len(a)),
                                          parameter_names=names,scenarios=cases)
                for scenario,u in result.items():
                    j = names.index("linked")
                    q = float(u["q"][j])
                    yield dict(**meta,proposal="linked_"+scenario,q=q,
                               gain=2*float(u["score"][j])-q,retained=q/float(z["q"][j]))


if __name__=="__main__":
    name,model,index,targets,labels,*options = sys.argv[1:]
    sites = list(map(float,targets.split(",")))
    names = labels.split(",")
    pending = {}
    def measure(d,key,t,_):
        if t not in sites or key.get("method","dual")!="dual":
            return pd.DataFrame(),[]
        if "frame" in key:
            tag = "crires"
            order = key["chip"]
            visit = str(key["frame"])
            day = 20230102
        else:
            tag = key["tag"]
            order,day = key["order"],key["civil"]
            visit = str(day) if tag=="rrMarch" else key["file"].split(".tar.gz")[0]
        k = (tag,order,visit,t)
        both = pending.setdefault(k,{})
        assert key["component"] not in both
        both[key["component"]] = d
        if len(both)<2:
            return pd.DataFrame(),[]
        a,b = both["A"],both["B"]
        del pending[k]
        meta = dict(tag=tag,order=order,day=day,visit=visit,rvA=a["info"]["rv"],rvB=b["info"]["rv"])
        data = contrast(a,b,names)
        support = dict(**meta,target=t,usable=data is not None)
        if data is not None:
            x,_,_,tr,valid,*_ = data
            center = valid&(abs(x-C*np.log(t))<=6.)
            support.update(columns=center.sum(),transmission=np.median(tr[center]) if center.any() else np.nan)
        return pd.DataFrame([support]),list(compare(data,t,names,meta))
    if name.startswith("eso"):
        from eso_science import run
        run(name,model,list(map(int,index.split(","))),[60000],options==["std"],measure)
    else:
        from rr_heads import run
        run(name,model,int(index),["flux",*names],
            ["direct","sites="+targets,"rrSlit","rrOuter","rrMarch",*options],measure)
    print("Unpaired traces",len(pending))
