"""Test the same gas responses on raw CRIRES+ flux from each component."""

import sys

import numpy as np
import pandas as pd

from eso_register import load
from rr_branch import project
from rr_science import C,E,SITE,atmosphere,fit,test


def registered(data,key,lamp):
    u,f,err,narrow = load(data,key)
    # Standard and science use the same dispersion reference.
    # Refit the zero point in science to allow for slit centering.
    offset = (u-u[15])*2./(u[2032]-u[15])-1.
    u -= lamp["shift"].median()+lamp.slope.median()*offset
    return u,f,err,narrow


def identity():
    d = pd.read_csv(E/"eso_id.csv")
    z = d.pivot(index=["frame","trace","extraction","method","order","chip"],
                columns="candidate",values="cost")
    ratio = (z.B/z.A).groupby(level=["trace","frame","extraction","method"]).median()
    result = {}
    for k,s in ratio.groupby(level="trace"):
        assert (s>1.).all() or (s<1.).all(),s
        result[k] = "A" if s.mean()>1. else "B"
    assert set(result.values())==set("AB")
    return result


def models(tag,c):
    if tag.startswith("mix"):
        from k_crires import bank
        prefix,law = tag.split("-")
        grid,library = bank(prefix,c)
        keys = [law+k for k in ("mix","weak_mix","strong_mix","narrow","wide")]
        return (grid,library[law+"disk"],{}),{k:library[k] for k in keys},keys
    if tag in ("width","head"):
        from k_crires import bank
        grid,library = bank(tag,c)
        if tag=="width":
            variants = ["ld_disk","pade","ld_pade","red","blue"]
        else:
            variants = ["quadratic","atlas_spin","half_high","iso","no_ch4","narrow_water"]
        return (grid,library["disk"],{}),{k:library[k] for k in variants},variants
    d = dict(np.load(f"data/{tag}_{c}.npz"))
    grid,f = d.pop("grid"),d.pop("flux")
    if "six" in d:
        names = ["six","all","remove"]
    else:
        names = [k for k in d if not k.startswith(("water","blend_"))]
    return (grid,f,d),{},names


def run(prefix,tag,chips,powers,standard=False,evaluate=test):
    log = pd.read_csv(E/"eso_split.csv")
    lsf = pd.read_csv(E/"eso_lsf.csv")
    targets = pd.read_csv("table4.csv").rest_um.unique()
    if tag=="gasLocal89":
        targets = pd.read_csv("anchors.csv").query("order==89").target.unique()
    if tag.startswith(("mix","cond")):
        from k_heads import SITES
        targets = np.unique(np.r_[targets,SITES[76],SITES[77]])
    if tag.startswith("cond"):
        targets = np.unique(np.r_[targets,2.34632672,2.31438413,2.313575,2.33125,2.303749])
    centers = np.unique(np.r_[targets,pd.read_csv("anchors.csv").target])
    ids = identity()
    data = np.load("data/eso_split.npz")
    library = {c:models(tag,c) for c in "AB"}
    rows,fits,profiles,branch = [],[],[],[]
    for chip in chips:
        group = log[(log.chip==chip)&(log.frame>=2)]
        assert len(group)==8
        x = load(data,group.key.iloc[0])[0]
        sky = atmosphere(x[0]-30.,x[-1]+30.)
        lamp = lsf[lsf.chip==chip]
        width = lamp.loc[lamp.ok==True,"R"].median()
        if standard:
            from eso_edge import response
            ref = log[log.chip==chip].merge(lamp,on=["chip","frame"],suffixes=("_trace",""))
            flats = {r.nod:response(data,r,sky) for r in ref.itertuples()}
        for r in group.itertuples():
            u,f,err,narrow = registered(data,r.key,lamp)
            c = ids[r.trace]
            # Broad initial guesses only. Both velocities are fitted on controls.
            rv = 17. if c=="A" else 20.
            model,variants,names = library[c]
            for power in powers:
                R = power or width
                if not np.isfinite(R):
                    continue
                for mode,flux in [("dual",f),("narrow",narrow)]:
                    key = dict(frame=r.frame,component=c,chip=chip,method=mode,power=power,R=R)
                    b = flats[r.nod] if standard else 1.
                    spec = np.exp(u/C),None,None,flux/b,(err/b)**2
                    def apply(star):
                        return fit(spec,r.bvc,rv,sky,star,centers,R,degree=2 if standard else 6)
                    d = apply(model)
                    fits.append(dict(**key,model="base",**d["info"]))
                    for k,y in variants.items():
                        alt = apply((model[0],y,{}))
                        fits.append(dict(**key,model=k,**alt["info"]))
                        d["good"] &= alt["good"]
                        d["response"][k] = alt["pred"]*alt["throughput"]/d["throughput"]-d["pred"]
                    for t in targets:
                        if not np.any(d["good"]&(abs(d["x"]-C*np.log(t))<50.)):
                            continue
                        sample,tests = evaluate(d,key,t,names)
                        if t==SITE and "six" in names:
                            for cut in (.65,.85,.95):
                                row = project(d,key,cut)
                                branch.append(row)
                                amp = np.clip(row["amp"],0.,2.)
                                for q in tests:
                                    if q["cut"]==cut and "score" in q:
                                        q["transfer"] = 2*amp*q["score"]-amp*amp*q["q"]
                        profiles.append(sample)
                        rows.extend(tests)
            print(r.key,len(fits),len(rows),flush=True)
    for name,z in [("fits",pd.DataFrame(fits)),("profiles",pd.concat(profiles)),
                   ("scores",pd.DataFrame(rows)),("branch",pd.DataFrame(branch))]:
        if len(z):
            z.to_csv(prefix+"_"+name+".csv",index=False,float_format="%.10g")


if __name__=="__main__":
    prefix,tag,chips,*powers = sys.argv[1:]
    standard = powers[-1]=="std"
    if standard:
        powers.pop()
    run(prefix,tag,list(map(int,chips.split(","))),list(map(int,powers)),standard)
