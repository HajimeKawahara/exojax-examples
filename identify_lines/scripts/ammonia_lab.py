"""Trace six CoYuTe lines to direct measurements and other observed branches."""

from collections import defaultdict
from heapq import heappop, heappush
from pathlib import Path

import numpy as np
import pandas as pd

E = Path("mceg/evidence")
SYM = {"A2'":2, "E'":3, 'A2"':5, 'E"':6}


def measurements(pii,laser=False):
    with open(f"data/{pii}-mmc1.txt",encoding="latin1") as f:
        for line in f:
            t = line.rstrip("\r\n").split("\t")
            if not t[0].strip().isdigit() or t[13-laser].strip()!="1":
                continue
            if laser and int(t[1])!=0:
                continue
            u = tuple(int(t[i]) for i in (22,25,26))
            l = tuple(int(t[i+laser]) for i in (35,38,39))
            yield (u,l), dict(index=int(t[0]),direct=float(t[1+laser]),
                              measured=float(t[2+2*laser]),calc=float(t[9]),
                              initial_nu=float(t[8]),lscd=np.nan if laser else float(t[4]))


def key(t,i):
    return int(t[i]),SYM.get(t[i+3],0),int(t[i+4])


def network():
    # Retain observed ground-state connections only. Neither a common
    # energy zero nor a fitted upper energy is needed for these paths.
    graph = defaultdict(list)
    labels = {}
    with open("data/Smola-mmc1.txt") as f:
        for line in f:
            t = line.split()
            nu,err,adj = map(float,t[:3])
            a,b = key(t,9),key(t,20)
            tag = t[-1]
            if nu<=0:
                continue
            if tag.startswith("22CaCeVaCa."):
                labels[a,b] = (tag,nu)
            if tag.startswith(("MAGIC","13DoHiYuTe","22CaCeVaCa","21CeCaCo")):
                continue
            if any(map(int,t[3:9]+t[14:20])) or {a[1],b[1]} not in ({2,5},{3,6}):
                continue
            for x,y,s in [(a,b,-1),(b,a,1)]:
                graph[x].append((y,s*nu,max(err,adj,1.e-6)**2,("+" if s>0 else "-")+tag))
    return graph,labels


def difference(graph,start,end):
    queue = [(0.,start,0.,"")]
    visited = set()
    while queue:
        cost,v,shift,path = heappop(queue)
        if v==end:
            return shift,np.sqrt(cost),path.strip()
        if v not in visited:
            visited.add(v)
            for w,dnu,var,tag in graph[v]:
                if w not in visited:
                    heappush(queue,(cost+var,w,shift+dnu,path+" "+tag))
    return np.nan,np.nan,""


def main():
    d = pd.read_csv(E/"ammonia_branch.csv")
    d = d[d.family&d.current.between(4576.6,4577.75)&(d.s1300>1.e-23)]
    levels = pd.read_csv(E/"coyute_levels.csv").set_index("id")
    keys = levels[["J","sym","block"]].apply(tuple,axis=1)
    assert len(d)==6 and keys.is_unique
    graph,labels = network()
    marvel = {}
    with open("data/Smola-mmc2.txt") as f:
        next(f)
        for line in f:
            t = line.split()
            marvel[key(t,6)] = float(t[11])
    spectra = {"FTS22":list(measurements("S0022407321004532")),
               "laser21":list(measurements("S002240732100354X",True))}
    matches,tests = [],[]
    for z in d.itertuples():
        u,l = keys[z.u],keys[z.l]
        primary, = [x for k,x in spectra["FTS22"] if k==(u,l)]
        tag,nu = labels[u,l]
        direct = primary["direct"]
        assert abs(primary["lscd"]-nu)<1.e-6 and abs(primary["initial_nu"]-z.initial)<.0001
        matches.append(dict(u=z.u,l=z.l,**primary,ratio=primary["measured"]/primary["calc"],
                            tag=tag,marvel=marvel[u]-marvel[l],old=z.old,current=z.current,
                            residual=z.current-direct,dv_kms=299792.458*np.log(z.old/direct)))
        for instrument,lines in spectra.items():
            for (a,b),x in lines:
                if a!=u or b==l or 4575.<x["direct"]<4579.:
                    continue
                # Use the raw center. The LSCD value shares the target line.
                shift,rss,path = difference(graph,l,b)
                pred = x["direct"]+shift
                tests.append(dict(u=z.u,l=z.l,instrument=instrument,**x,shift=shift,
                                  ground_rss=rss,path=path,predicted=pred,error=pred-direct))
    for tag,rows in [("lines",matches),("checks",tests)]:
        pd.DataFrame(rows).to_csv("lab_"+tag+".csv",index=False,float_format="%.12g")


if __name__=="__main__":
    main()
