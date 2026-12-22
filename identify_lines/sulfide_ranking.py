"""Ask whether H2S is needed after fitting six neighboring water intensities."""

import sys

import numpy as np
import pandas as pd

from check_atlas import C
from exojax.utils.information import orthramp,orthramp_gaussian

SITES = [2.07405,1.98139,1.94519]
PPM = [25,35,45,60]
KEYS = ["drop","zero","rest","revert"]+[f"{k}{n}" for k in ("ppm","drop") for n in PPM]


def score(d,key,t,names):
    if t not in SITES:
        return pd.DataFrame(),[]
    v = d["x"]-C*np.log(t)
    g = d["response"]
    modes = [k for k in g if k.startswith("blend_strength")]
    assert len(modes) in (6,12)
    # Preserve the six atmosphere and contrast modes used by the standard fit.
    other = [k for k in g if k.startswith("blend_") and k not in modes]
    fixed = np.column_stack([d["control"][:,:6]]+[g[k] for k in other])
    free = np.column_stack([g[k] for k in modes])
    design = np.column_stack([d["pred"],d["pred"]*v/50.,d["shift"]])
    trial = np.column_stack([g[k] for k in KEYS])
    rows,sample = [],[]
    for cut in (.65,.85,.95):
        use = d["good"]&(abs(v)<=50.)&(d["tr"]>=cut)
        center = use&(abs(v)<=6.)
        if use.sum()<12:
            continue
        size = max(64,1<<(int(use.sum())-1).bit_length())
        white = d["white"](use)
        def pad(a):
            return np.pad(white(a),[(0,size-use.sum()),(0,0)][:a.ndim])
        def core(y):
            a = y[center]/d["tr"][center]/d["contrast"]
            return a.mean() if len(a) else np.nan
        meta = dict(**key,target=t,cut=cut,pixels=use.sum(),central=center.sum(),
                    obs=core(d["resid"]),removed=core(g["drop"]),restored=core(g["revert"]))
        sample.append(meta.copy())
        def measure(ctrl,responses):
            return orthramp_gaussian(pad(d["resid"]),pad(design),pad(responses),
                                    np.ones(size),gaussian_modes=pad(ctrl))
        base = measure(fixed,np.column_stack([trial,free]))
        tests = dict(fixed=base,prior=measure(np.column_stack([fixed,free]),trial))
        b = np.asarray(base["normal_responses"])
        if "Gram" in sys.argv[1]:
            # The same six line probabilities apply to both components of
            # an unresolved binary. Store only the projected inner products.
            common = [sum(b[:,len(KEYS)+j] for j,k in enumerate(modes)
                          if k.startswith(f"blend_strength{i}")) for i in range(6)]
            basis = np.column_stack([base["normal_residual"],b[:,0],*common])
            gram = basis.T@basis
            sample[-1].update({f"g{i}{j}":gram[i,j] for i in range(8) for j in range(i,8)})
        if use.sum()>=len(modes)+15:
            # The Gaussian mode priors append rows to the whitened vectors.
            tests["free"] = orthramp(base["normal_residual"],b[:,len(KEYS):],b[:,:len(KEYS)],np.ones(len(b)))
        for case,r in tests.items():
            gain = np.asarray(2*r["score"]-r["q"])
            q = float(r["q"][0])
            initial = float(base["q"][0])
            diffs = {f"keep{n}":gain[KEYS.index(f"ppm{n}")]-gain[KEYS.index(f"drop{n}")] for n in PPM}
            rows.append(dict(**meta,scenario=case,keep=-gain[0],any_sulfur=-gain[1],
                             keep_rest=-gain[2],revert=gain[3],q=q,
                             retained=q/initial if initial>1.e-14 else np.nan,**diffs))
    return pd.DataFrame(sample),rows


def bounded(d,key,t,names):
    from rr_science import test
    if t not in SITES:
        return pd.DataFrame(),[]
    sample,rows = test(d,key,t,names)
    # Keep the alternative models in the scores and only the principal
    # contrasts on every pixel.
    sample = sample.drop(columns=[k for k in names if k not in
        ("drop","revert","grid_bound10","native_drop","native_bound10")])
    return sample,[r for r in rows if r.get("scale")==1.]


if __name__=="__main__":
    name,source,order,*args = sys.argv[1:]
    evaluate = score
    if source.startswith("sBound"):
        data = np.load(f"data/{source}_A.npz")
        KEYS = [k for k in data if k not in ("grid","flux") and not k.startswith("blend_")]
        evaluate = bounded
    if name.startswith("eso"):
        from eso_science import run
        run(name,source,[int(order)],[60000,0],False,evaluate)
    else:
        from rr_heads import run
        run(name,source,int(order),["flux",*KEYS],args,evaluate)
