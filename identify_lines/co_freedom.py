"""Control for velocity broadening, CO abundance and neighboring opacity."""

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from disk import integrate,rings
from exojax.rt.emis import ArtEmisPure
from exojax.utils.information import orthramp_compare,orthramp_gaussian
from check_atlas import C

FREE = ["width","pressure","column","spin","blur","switch","no_ch4"]
TEST = ["lab","short","small","labels","mix"]


def build(tag):
    for c in "AB":
        z = np.load(f"data/slabMM_{c}_layers.npz")
        d = np.load(f"data/condReach_{c}.npz")
        out = {k:d[k] for k in d.files if k.startswith("blend_") or k in TEST+FREE+["flux","grid"]}
        art = ArtEmisPure(.001,50.,len(z["temp"]),nu_grid=z["grid"],nstream=24)
        def disk(dx=0.,dv=0.):
            kernel = rings(art.mus,art.weights,.75,z["spin"]+dv)
            intensity = art.run_intensity(z["opacity"]+dx,z["temp"])
            return integrate(np.asarray(intensity),kernel)[::-1]
        f = disk()
        norm = np.quantile(f,.8)
        np.testing.assert_allclose(f/norm,d["flux"],atol=1.e-10)
        out["width"] = .2*(d["wide"]-d["narrow"])
        out["column"] = .5*(disk(.1*z["co"])-disk(-.1*z["co"]))/norm
        out["spin"] = .5*(disk(dv=1.)-disk(dv=-1.))/norm
        out["blur"] = (gaussian_filter1d(f,2./.75)-f)/norm
        np.savez_compressed(f"{tag}_{c}.npz",**out)
        print(c,*(f"{k}={np.max(abs(out[k][100:-100])):.5f}" for k in FREE))


def evaluate(d,key,t,names):
    scores,rows = [],[]
    if t not in (2.352295,2.32248,2.29338,2.29393,2.32392):
        return pd.DataFrame(),rows
    v = d["x"]-C*np.log(t)
    cases = [("single",abs(v)<=50.)]
    if t==2.29338:
        cases.append(("both",(v>=-50.)&(v<=C*np.log(2.29393/t)+50.)))
    g = d["response"]
    for region,mask in cases:
        use = d["good"]&mask&(d["tr"]>=.85)
        if use.sum()<16:
            continue
        white = d["white"](use)
        size = max(64,1 << (int(use.sum())-1).bit_length())
        def pad(a):
            return np.pad(white(a),[(0,size-use.sum()),(0,0)][:a.ndim])
        y = d["pred"]
        base = np.column_stack([y,y*v/50.,d["shift"]])
        modes = np.column_stack([g[n] for n in TEST+FREE])
        result = orthramp_gaussian(pad(d["resid"]),pad(base),pad(modes),np.ones(size),
                                   gaussian_modes=pad(d["control"]))
        r = result["normal_residual"]
        a = result["normal_responses"]
        checks = dict(reference=[],width=FREE[:1],co=FREE[:3],velocity=FREE[3:5],
                      methane=FREE[5:],combined=FREE)
        allfits = orthramp_compare(r,a[:,len(TEST):],a[:,:len(TEST)],np.ones(len(r)),
                                   parameter_names=FREE,scenarios=checks)
        meta = dict(**key,target=t,window=region,n=use.sum())
        for scenario,b in allfits.items():
            for i,k in enumerate(TEST):
                q,h = float(b["q"][i]),float(b["score"][i])
                original = float(result["q"][i])
                rows.append(dict(**meta,scenario=scenario,proposal=k,q=q,score=h,projected=2*h-q,
                                 retained=q/original if original>1.e-18 else np.nan))
        for i,k in enumerate(FREE):
            z = np.asarray(a[:,len(TEST)+i])
            signal = np.asarray(a[:,0])
            norm = np.linalg.norm(z)*np.linalg.norm(signal)
            scores.append(dict(**meta,response=k,cosine=z@signal/norm if norm>1.e-15 else np.nan,
                               gain=z@(2.*np.asarray(r)-z)))
    return pd.DataFrame(scores),rows


if __name__=="__main__":
    name,*args = sys.argv[1:]
    if not args:
        build(name)
    elif args[0]=="eso":
        from eso_science import run
        run(name,"condFree",[31,32],[60000],True,evaluate)
    else:
        from rr_heads import run
        run(name,"condFree",int(args[0]),["flux"]+TEST+FREE,args[1:],evaluate)
