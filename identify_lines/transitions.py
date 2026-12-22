"""Trace the named predictions to their term values and signed W2024 records."""

from pathlib import Path

import numpy as np
import pandas as pd

from anchors import EVIDENCE, groups, predict
from catalog import states, water


def predictions():
    for m, sites in groups()[0].items():
        for site in sites:
            upper, alt = groups()[1][site]
            name, de = list(predict(site))[0 if alt == "UCL" else -1]
            for k, (u, l) in enumerate(zip(upper, site[1+len(upper):]), 1):
                yield dict(order=m, target=site[0], prediction=name, line=k, u=u, l=l,
                           du=de[u], dl=de[l])


def positions(d):
    frames = []
    for path in sorted(Path("data").glob("water??.npz")):
        block = water(int(path.stem[-2:]))
        frames.append(block.loc[block.u.isin(d.u), ["u", "l", "nu", "A", "S"]])
    result = d.merge(pd.concat(frames), how="left", validate="many_to_one")
    assert result.nu.notna().all()
    z = states()
    net = pd.read_csv(EVIDENCE/"network.csv", index_col="level")
    ucl = pd.read_csv(EVIDENCE/"ucl.csv", index_col="level")
    outside = pd.read_csv("data/outside.dat").pivot(index="level", columns="mode", values="energy")
    trend = pd.read_csv(EVIDENCE/"ladder.csv", index_col="level")
    for endpoint in ("u", "l"):
        levels = result[endpoint]
        result[endpoint+"_pok"] = [" ".join(map(str, q)) for q in z["labels"][levels]]
        for col in ["status", "labels", "symmetry", "n", "unc", "factor"]:
            result[endpoint+"_"+col] = levels.map(net[col])
        result[endpoint+"_ucl"] = levels.map(ucl.ucl).astype("Int64")
    def difference(e):
        return result.u.map(e) - result.l.map(e)
    result["proposed"] = result.nu + result.du - result.dl
    result["rest_um"] = 1.e4/result.proposed
    result["w24"] = result.nu + difference(net.delta)
    result["trend_u"] = result.u.map(trend.delta)
    for mode in outside:
        result[mode] = difference(outside[mode])
    result["ucl"] = result.nu + difference(ucl.adopted_delta)
    ref = pd.read_csv("data/1H2-16O__UCLH2O296.trans.bz2", sep=r"\s+",
                      names=["u_ucl", "l_ucl", "ucl_A", "reference_only"])
    return result.merge(ref, how="left", validate="many_to_one")


if __name__ == "__main__":
    p = positions(pd.DataFrame(predictions()))
    p.to_csv("transitions.csv", index=False, float_format="%.13g")
    pairs = set(zip(p.u, p.l))
    e = pd.read_csv("data/edges.dat")
    direct = pd.MultiIndex.from_frame(e[["u", "l"]]).isin(pairs)
    virtual = (e.u.isin(p.u) | e.l.isin(p.u)) & e.tag.str.startswith("24virt")
    link = (e.u == 221775) & (e.l == 203836)
    e["role"] = np.select([direct, virtual, link], ["pair", "virtual", "link642"], default="")
    e[e.role != ""].to_csv("measurements.csv", index=False, float_format="%.12g")
    print(len(p), len(pairs), direct.sum(), virtual.sum(), link.sum())
