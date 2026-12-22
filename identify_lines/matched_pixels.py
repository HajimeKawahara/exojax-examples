"""Compare two science fits on identical detector pixels and nights."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

E = Path("mceg/evidence")
KEY = ["order","target","file","tag","civil","component"]


def load(prefix,m):
    fits = pd.read_csv(E/f"{prefix}{m}_fits.csv").query("model=='disk'")
    p = pd.read_csv(E/f"{prefix}{m}_profiles.csv")
    p = p.merge(fits[["file","rv","contrast"]],on="file",validate="m:1")
    # Undo the fitted Doppler shift. The original wavelength solution and
    # barycentric correction are common to both reductions of a given file.
    p["x"] = p.v+p.rv
    p["raw_difference"] = p.raw-p.base
    np.testing.assert_allclose(p.raw_difference,p.tr.clip(.05)*p.contrast*p.residual,atol=2.e-8)
    return p[KEY+["x","v","tr","residual","raw_difference"]].sort_values("x")


def compare(a,b):
    b["index_b"] = np.arange(len(b))
    b["x_b"] = b.x
    d = pd.merge_asof(a,b,on="x",by=KEY,tolerance=.001,suffixes=("_a","_b"),direction="nearest")
    d = d.dropna(subset="index_b").copy()
    assert d.index_b.is_unique
    assert (d.x-d.x_b).abs().max()<1.e-5
    print(len(a),len(b),len(d),abs(d.v_b-d.v_a).max())
    # Require both definitions of the rest-frame window and both cuts.
    d["dv"] = np.maximum(abs(d.v_a),abs(d.v_b))
    d["transmission"] = np.minimum(d.tr_a,d.tr_b)
    rows = []
    for width in [6.,50.]:
        for cut in [.65,.85,.95]:
            g = d[(d.dv<=width)&(d.transmission>=cut)].copy()
            for name in ["a","b"]:
                g["sq_"+name] = g["raw_difference_"+name]**2
            f = g.groupby(KEY).agg(pixels=("x","size"),first=("residual_a","mean"),
                        second=("residual_b","mean"),ms1=("sq_a","mean"),ms2=("sq_b","mean"))
            rows.append(f.assign(width=width,cut=cut).reset_index())
    return pd.concat(rows)


if __name__=="__main__":
    name,first,second,*orders = sys.argv[1:]
    rows = [compare(load(first,m),load(second,m)) for m in orders]
    d = pd.concat(rows,ignore_index=True)
    d["better"] = d.ms2<d.ms1
    d.to_csv(name+"_pixels.csv",index=False,float_format="%.10g")
    k = ["order","target","tag","component","width","cut"]
    nights = d.groupby(k+["civil"])[["first","second","ms1","ms2"]].mean()
    out = nights.assign(improve=nights.ms2<nights.ms1).groupby(k).agg(
        nights=("first","size"),first=("first","median"),second=("second","median"),
        improve=("improve","sum"),rms1=("ms1","mean"),rms2=("ms2","mean"))
    out[["rms1","rms2"]] = np.sqrt(out[["rms1","rms2"]])
    out.to_csv(name+"_nights.csv",float_format="%.10g")
