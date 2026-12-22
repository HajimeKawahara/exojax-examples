"""Compare the same atmospheres directly on three RRISA seasons."""

import sys

import numpy as np
import pandas as pd

from k_heads import SITES
from rr_flat import correct
from rr_science import C,E,atmosphere,fit,read_order,resolution,spectra,test
from profiles import fwhm


def combine(library,r,m,lookup):
    if r.civil<20190000 and not r.file.endswith((".low",".high")):
        p = lookup.loc[r.file]
        mix = p.mix
        a,b = (read_order(c,m)[-1] for c in "AB")
        a += p["shift"]-.5*p.split
        b += p["shift"]+.5*p.split
        rv = mix*a+(1-mix)*b
        first,second = library
        x,y = first["grid"],second["grid"]
        g = {k:mix*first[k]+(1-mix)*np.interp(x+a-b,y,second[k]) for k in first
             if k!="grid" and not k.startswith("blend_")}
        # A local continuum error or unresolved blend can differ between
        # components. Keep separate Gaussian modes for the mixed spectra.
        for i,star in enumerate(library):
            for k,value in star.items():
                if k.startswith("blend_"):
                    g[k+str(i)] = mix*value if not i else (1-mix)*np.interp(x+a-b,y,value)
        return "AB",rv,mix,dict(grid=x+a-rv,**g)
    p = lookup.loc[r.file]
    c = "A" if p.ratio>1. else "B"
    return c,p["rv"+c],float(c=="A"),library[int(c=="B")]


def run(name,prefix,m,labels,tags,evaluate=test):
    direct = tags[0]=="direct"
    if direct:
        tags.pop(0)
    std = float(tags.pop(0)[4:]) if tags[0].startswith("std=") else None
    edge = std is not None and tags[0]=="edge"
    if edge:
        tags.pop(0)
    profile = pd.read_csv(E/tags.pop()) if tags[-1].endswith(".csv") else None
    library = [dict(np.load(f"data/{prefix}_{c}.npz")) for c in "AB"]
    for star in library:
        if "flux" in star and not direct:
            for k in labels[1:]:
                star[k] += star["flux"]
    targets = SITES.get(m)
    if tags[0].startswith("sites="):
        targets = [float(t) for t in tags.pop(0)[6:].split(",")]
    if targets is None:
        anchors = pd.read_csv("anchors.csv")
        extras = {86:[2.07405,2.0720831,2.0781117],87:[2.0574958],100:[1.78081],
                  101:[1.78081],103:[1.73535,1.7407658],
                  110:[1.62640,1.62501,1.6276223,1.6289114,1.6303949,1.638202],
                  118:[1.51877],119:[1.51877]}
        targets = anchors.loc[anchors.order==m,"target"].tolist()+extras.get(m,[])
    mask = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target,targets])
    def read(t):
        if t in ("rrSlit","rrPin"):
            from spring_slit import slit
            return slit(t,[m])
        return spectra(t)
    observations = [read(t) for t in tags]
    w = np.concatenate([s[m][:,0] for log,s in observations])
    sky = atmosphere(C*np.log(w.min())-10.,C*np.log(w.max())+10.)
    fits,rows,samples = [],[],[]
    for tag,(log,data) in zip(tags,observations):
        if tag=="rrSpring":
            ids = pd.read_csv(E/"rrShared_fits.csv").query("order==@m").set_index("file")
        else:
            ids = pd.read_csv(E/(tag+"_templates.csv")).query("method=='coadd'").set_index("file")
        for r,s in zip(log.itertuples(),data[m]):
            if r.file not in ids.index:
                continue
            c,rv,mix,star = combine(library,r,m,ids)
            if tag=="rrSlit":
                x = C*np.log(s[0,np.isfinite(s[3])])+r.bvc-rv
                if not any(np.any(abs(x-C*np.log(t))<75.) for t in targets):
                    print("No spatial support near any target",m,r.file,flush=True)
                    continue
            R = C/fwhm(s[0].mean()) if r.civil<20190000 else 45000.
            if profile is not None:
                R = resolution(profile,r,m)
            key = dict(file=r.file,tag=tag,order=m,component=c,mix=mix,civil=r.civil,R=np.median(R))
            if "mix" in labels:
                key["fraction_A"] = key.pop("mix")
            if std is None:
                spec = correct(s,"continuum",m,r.civil,None)
            else:
                from rr_flat import standard
                spec = standard(s,profile,r,m,sky,R,std,edge)
            base = None
            for lab in (labels[:1] if direct else labels):
                g = {k:z for k,z in star.items() if direct and (k in labels[1:] or k.startswith("blend_"))}
                d = fit(spec,r.bvc,rv,sky,(star["grid"],star[lab],g),mask,R)
                fits.append(dict(**key,model=lab,**d["info"]))
                if base is None:
                    base = d
                else:
                    # Each prediction has its own off-target fit. Express
                    # their difference on the same detector pixels and scale.
                    base["good"] &= d["good"]
                    base["response"][lab] = d["pred"]*d["throughput"]/base["throughput"]-base["pred"]
            for t in targets:
                prof,tests = evaluate(base,key,t,labels[1:])
                samples.append(prof)
                rows.extend(q for q in tests if direct or q.get("scale",1.)==1.)
            print(tag,r.file,len(fits),flush=True)
    for label,d in [("fits",pd.DataFrame(fits)),("scores",pd.DataFrame(rows)),("profiles",pd.concat(samples))]:
        d.to_csv(name+"_"+label+".csv",index=False,float_format="%.10g")


if __name__=="__main__":
    name,prefix,m,labels,*tags = sys.argv[1:]
    run(name,prefix,int(m),labels.split(","),tags)
