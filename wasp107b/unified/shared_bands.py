"""Camera minus G395H feature depths with an unknown shared planetary spectrum."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from chromatic import Corrected
from leakage import W, operators, solve
from passbands import U, arrays, layout

BANDS = dict(F322W2=[(2.95,3.05),(3.184,3.236),(3.28,3.36)],
             F444W=[(4.,4.08),(4.23,4.36),(4.52,4.82),(4.55,4.85)])


def run(k,law="reported",steps="2000"):
    out = Path(os.environ["MCEG_RESULT"])
    g = arrays()[0]
    groups = layout()[0]
    star = np.load(U/"uIP/stellar.npz")["ratios"]
    t = g["b"][:,g["use"]]
    results,weights = {},{}
    old = json.loads((U/"uLeak/leakage.json").read_text())
    for mode in ("means","native","sing"):
        y,c,x,r,left,right = operators(k,mode,columns=col if mode=="native" else None)
        split = len(left)
        if law=="Three":
            from errors import selected
            cam = selected("Three-full").obs[k]
            np.testing.assert_allclose(y[:split],cam.data[left])
            c[:split,:split] = cam.cov[np.ix_(left,left)]
        else:
            assert law=="reported"
        if mode=="means":
            col = np.flatnonzero(np.any(t[right]!=0.,axis=0))
            b = t[np.ix_(right,col)]
            assert np.allclose(b.sum(1),1.)
        product = (r@r.T).toarray()
        if mode=="sing" and law=="reported":
            a = solve(k,mode,{},[1000],given=(y,c,x,r,left,right),product=product)
            ref = old[k+mode]["results"]["1000"]
            for key in ("sd","bias","slope"):
                np.testing.assert_allclose(a["results"][1000][key],ref[key],atol=1.e-4)
        s = star[groups["Sing" if mode=="sing" else "G395H"]]
        if mode=="native":
            s = s[g["use"]]
        if mode=="means":
            s = g["b"]@s
        mix = .95+.05*np.vstack([star[groups[k][left]],s[right]])
        visits = [(sel,Corrected(y[sel],c[sel,sel],mix[sel],mix[sel]))
                  for sel in (slice(split),slice(split,None))]
        for lo,hi in BANDS[k]:
            step = r@((W>=lo)&(W<=hi)).astype(float)
            target = np.c_[x,x[:,:2]*step[:,None]]
            given = y,c,target,r,left,right
            save = {}
            a = solve(k,mode,save,[500,1000,2000],given=given,product=product,iterations=int(steps))
            for radius,v in a["results"].items():
                label = f"{mode}/{lo:g}/{radius}"
                h = weights[label] = save[f"{k}{mode}_{radius}"]
                np.testing.assert_allclose(h@target,[0,0,0,0,1,-1],atol=1.e-7)
                if mode=="native":
                    # Lift the means contrast to the original detector samples.
                    prior = weights[label.replace("native","means")]
                    lifted = np.r_[prior[:split],b.T@prior[split:]]
                    np.testing.assert_allclose(lifted@target,h@target,atol=1.e-7)
                    z = results[label.replace("native","means")]
                    np.testing.assert_allclose([lifted@y,np.sqrt(lifted@c@lifted)],
                                               [z["camera_minus_g"],z["sd"]],atol=1.e-6)
                    assert np.isclose(z["bias"],radius*np.linalg.norm(r.T@lifted)*
                                      np.sqrt(r.indices.max()-r.indices.min()+1))
                    assert v["bias"]+3*v["sd"]<=z["bias"]+3*z["sd"]+v["dual_gap"]+.01
                d = v.pop("slope")
                bounds = []
                for sign in (-1.,1.):
                    level,offset,variance = np.array([a.bound(sign*h[i]) for i,a in visits]).T
                    bounds.append(sign*(level.sum()+300.*offset.sum()+v["bias"]+3.*np.linalg.norm(variance)))
                quiet = d+np.array([-1.,1.])*(v["bias"]+3.*v["sd"])
                assert bounds[0]<=quiet[0]+1.e-7 and bounds[1]>=quiet[1]-1.e-7
                results[label] = dict(v,camera_minus_g=d,feature=[lo,hi],mixtures=bounds,
                    quiet=quiet.tolist(),span=[a["lo"],a["hi"]],rows=a["n"])
            print(k,mode,lo,flush=True)
        weights[mode+"Left"],weights[mode+"Right"] = left,right
        out.with_name("levels.json").write_text(json.dumps(results,allow_nan=False))
    np.savez(out.with_name("weights.npz"),**weights)
    out.write_text(json.dumps(dict(summary="Camera minus G395H depth contrast with independent continua and a bounded unknown common spectrum.")))


if __name__=="__main__":
    run(*sys.argv[1:])
