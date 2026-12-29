"""Absolute and localized residual checks for the common atmosphere."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2

from criteria import rate
from forecast import ROOT,read
from joint import Joint,released
from model import SCALE,START
from observations import inputs

N = 100000


def basis(d,table,key):
    t = int(table[key+"_best"][1])
    tag = key+"_"+str(t)
    def residual(name):
        p = table[name+"_p"]
        return np.r_[d.residual(table[name+"_y"]),(p[10:12]-START[10:12])/SCALE[10:12]]
    z = residual(tag)
    jac = table[tag+"_jac"][:-1]*SCALE[table[tag+"_free"]]
    temps = sorted(int(k.split("_")[-2]) for k in table if k.startswith(key+"_") and k.endswith("_chi"))
    # Use the nearest profile chord for the temperature derivative. Changes in
    # other parameters are projected away with the pre-existing fit columns.
    others = [u for u in temps if u!=t]
    if others:
        a = max([u for u in others if u<t],default=t)
        b = min([u for u in others if u>t],default=t)
        change = residual(key+"_"+str(b))-residual(key+"_"+str(a))
        jac = np.column_stack([jac,change*SCALE[1]/(b-a)])
    pieces,windows = {},[]
    n = 0
    for k,obs in d.obs.items():
        m = len(obs.data)
        if k=="G395H":
            for j in (0,1):
                pieces["NRS"+str(j+1)] = np.flatnonzero(obs.d==j)
        else:
            pieces[k] = n+np.arange(m)
            v = d.remove[k]
            jac = np.column_stack([jac,np.pad(v,((n,len(z)-n-m),(0,0)))])
            for size in (1,2,3,4,6,8):
                for i in range(m+1-size):
                    windows.append((k,n+i,n+i+size,obs.wave[i],obs.wave[i+size-1]))
        n += m
    u,s,_ = np.linalg.svd(jac,full_matrices=False)
    use = s>s[0]*1.e-8
    return tag,z,u[:,use],pieces,windows


def check(d,table,key,rng):
    tag,z,u,parts,windows = basis(d,table,key)
    n,rank = u.shape
    df = n-rank
    prob = chi2.cdf(z@z,df)
    row = dict(label=tag,total=float(z@z),rank=int(rank),df=int(df),
               tail=2.*min(prob,chi2.sf(z@z,df)),blocks={})
    for k,ix in parts.items():
        # Eigenvalues of the fitted residual covariance on just these rows.
        l = np.clip(1.-np.linalg.svd(u[ix],compute_uv=False)**2,0.,1.)
        null = rng.chisquare(1.,(N,len(l)))@l
        if len(ix)>len(l):
            null += rng.chisquare(len(ix)-len(l),N)
        v = z[ix]@z[ix]
        low = np.sum(null<=v)
        row["blocks"][k] = dict(q=v,interval=np.quantile(null,[.025,.975]).tolist(),
                                  smaller_tail=rate(int(min(low,N-low)),N))
    ix = np.concatenate([v for k,v in parts.items() if not k.startswith("NRS")])
    off = ix[0]
    np.testing.assert_array_equal(ix,np.arange(off,off+len(ix)))
    a,b = np.array([r[1:3] for r in windows]).T-off
    def sums(x):
        q = np.pad(x.cumsum(0),((1,0),(0,0)))
        return q[b]-q[a]
    sd = np.sqrt((b-a)-np.sum(sums(u[ix])**2,axis=1))
    assert sd.min()>0.
    measured = sums(z[ix,None])[:,0]/sd
    v,w = np.linalg.eigh(np.eye(len(ix))-u[ix]@u[ix].T)
    root = w*np.sqrt(np.maximum(v,0.))
    maximum = []
    for _ in range(N//1000):
        y = root@rng.normal(size=(len(ix),1000))
        maximum.extend(np.max(abs(sums(y)/sd[:,None]),axis=0))
    maximum = np.asarray(maximum)
    row["regions"] = {}
    for k in d.remove:
        i = np.argmax(abs(measured)*np.array([r[0]==k for r in windows]))
        row["regions"][k] = dict(um=windows[i][3:],z=measured[i],tail=rate(maximum>=abs(measured[i])))
    row["windows"] = len(windows)
    row["threshold"] = np.quantile(maximum,.95)
    print(tag,"global",round(row["total"],2),df,round(row["tail"],5),
          "block p",[(k,round(2.*v["smaller_tail"]["estimate"],4)) for k,v in row["blocks"].items()],
          "scan p",[(k,round(v["tail"]["estimate"],4)) for k,v in row["regions"].items()],flush=True)
    return row


def run(source,band,keys):
    out = Path(os.environ["MCEG_RESULT"])
    table = read(source+"/fits.npz")
    data = released()
    if band=="extended":
        from dust import extended
        data = extended()
    rng = np.random.default_rng(107852)
    g,y = inputs(),np.load(ROOT/"score/released.npy")
    report = {}
    for tag in keys.split(","):
        trial = Joint(g,y,data,tag.split("_")[0])
        report[tag] = check(trial,table,tag,rng)
    out.with_name("residuals.json").write_text(json.dumps(report,indent=2))
    out.write_text(json.dumps(dict(summary="Common atmosphere residuals and a multiscale scan of the four other visits. Local profile projection with continuum terms.",
               metrics={k:dict(value=v["tail"],unit="probability") for k,v in report.items()})))


if __name__=="__main__":
    run(*sys.argv[1:])
